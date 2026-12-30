"""
cond_pnp_alternate.py

The INTERSECTION of conditional sampling and PnP optimization: an iterative
scheme that alternates a conditional-diffusion refinement with an exact
data-consistency solve, annealing the diffusion temperature as it goes.

Structure (DiffPIR-style, Zhu et al. 2023 -- ref [6] of the Deutsch report):

    for t in t_start ... t_end   (annealed):
        # 1. PRIOR step -- the conditional model refines the CURRENT estimate
        x_t   = sqrt(abar_t) z(x) + sqrt(1 - abar_t) eps
        x0    = Tweedie( eps_theta(x_t, y, t) )        # conditioned on y
        # 2. DATA step -- exact prox, closed form in Fourier
        x     = argmin_u  0.5||Au - y||^2 + (rho_t/2)||u - x0||^2
              = irfft( (conj(K) Y + rho_t X0) / (|K|^2 + rho_t) )

Why this and not the closed-form anchor
---------------------------------------
`--reg anchor` in graikos_deconvolve.py solves the same data step but against
a FROZEN target c = S(y) computed once. With no feedback the data term can
only blend toward c, so it inherits c's errors: in-distribution it reproduced
the sampler exactly (lam 0.1..100 all gave 91.7% / flux 1.05), and on
held-out K50 it could not fix the sampler's 1.88x flux error at any lam.

Here x0 is RECOMPUTED from the current x at every iteration, so the prior and
the data term negotiate: the data step moves x, the model responds to the
moved x, and the fixed point satisfies both. That feedback is what let the
iterative red-cond recover flux 0.990 on held-out data where the frozen
anchor stayed at 1.83-2.18x.

rho_t controls the balance and is annealed like the temperature: small rho =
trust the data, large rho = trust the model. The standard DiffPIR choice ties
it to the noise level, rho_t = zeta * sigma_n^2 / sigma_t^2, so the prior is
trusted most when the iterate is still noisy.

Usage:
  python cond_pnp_alternate.py --input patches/blurry/fits/grid_00002_original.fits \
      --truth patches/sharp/fits/grid_00002_original.fits \
      --psf-file psf_true.fits --flux-scale 21.075 --iters 60
"""

import argparse
import os

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm

from astropy.io import fits

from cond_denoiser import ConditionalDenoiser


# ----------------------------------------------------------------------------
def make_otf(kernel, shape):
    H, W = shape
    k = np.asarray(kernel, dtype=np.float64); k = k / k.sum()
    pad = np.zeros((H, W)); kh, kw = k.shape
    pad[:kh, :kw] = k
    pad = np.roll(pad, (-(kh // 2), -(kw // 2)), axis=(0, 1))
    K = np.fft.rfft2(pad)
    return K, (np.conj(K) * K).real


def data_prox(x0, y, K, K2, rho):
    """argmin_u 0.5||Au - y||^2 + (rho/2)||u - x0||^2, exactly, in Fourier."""
    num = np.conj(K) * np.fft.rfft2(y) + rho * np.fft.rfft2(x0)
    return np.fft.irfft2(num / (K2 + rho), s=y.shape)


def sig_std(a, iters=5, k=3.0):
    a = np.asarray(a, np.float64).ravel().copy()
    for _ in range(iters):
        m, s = np.median(a), np.std(a)
        keep = np.abs(a - m) < k * s
        if keep.sum() in (0, a.size):
            break
        a = a[keep]
    return float(np.std(a))


def show(ax, img, title):
    lw = max(sig_std(img), 1e-30)
    ax.imshow(img, origin="lower", cmap="gray",
              norm=AsinhNorm(linear_width=lw, vmin=float(img.min()),
                             vmax=float(img.max())))
    ax.set_title(title, fontsize=10); ax.axis("off")


# ----------------------------------------------------------------------------
# CHAIN mode: the generative trajectory, with data-fidelity steps interleaved
# ----------------------------------------------------------------------------
def run_chain(d, y_raw, y, K, K2, args):
    """Follow the reverse diffusion chain x_T -> ... -> x_0, inserting a
    data-fidelity step between consecutive reverse steps.

    This is what "supplement the generative process with PnP optimization"
    means literally. Per step t:

        eps  = eps_theta(z_t, y, t)                  # conditional model
        z0   = (z_t - sqrt(1-abar_t) eps)/sqrt(abar_t)   # Tweedie estimate
        --- data fidelity, in LINEAR FLUX space ---
        x0   = to_flux(z0)
        x0  <- x0 - gamma A^T(A x0 - y)              # --dc-steps gradient steps
               (or the exact prox if --dc-exact)
        z0   = to_net(x0)
        --- continue the chain from the CORRECTED z0 ---
        z_{t-1} = sqrt(abar_{t-1}) z0 + sqrt(1-abar_{t-1}-sigma^2) eps
                  + sigma * noise

    The distinction from `--mode restart` (the original behaviour) is that
    the diffusion STATE z_t is carried forward: the noise level decreases
    monotonically along one trajectory, and each data correction is folded
    back into that trajectory. Restart mode instead re-noises the current
    clean estimate with a fresh eps at every iteration, so no trajectory is
    maintained.
    """
    dev = d.device
    y_t = torch.from_numpy(np.asarray(y, dtype=np.float32))[None, None].to(dev)
    yr_t = torch.from_numpy(np.asarray(y_raw, dtype=np.float32))[None, None].to(dev)
    y_z = d.to_z(yr_t / d.flux_ratio)                       # conditioning
    null = torch.zeros_like(y_z)

    # complex64 / float32: numpy's FFT kernels are complex128, and letting
    # them promote x0 to double makes the next model call fail (the network
    # weights are float32).
    Kt = torch.from_numpy(K.astype(np.complex64)).to(dev)
    K2t = torch.from_numpy(K2.astype(np.float32)).to(dev)
    HW = y.shape

    def A(u):
        return torch.fft.irfft2(torch.fft.rfft2(u) * Kt, s=HW)

    def AT(u):
        return torch.fft.irfft2(torch.fft.rfft2(u) * Kt.conj(), s=HW)

    grid = np.unique(np.linspace(max(args.t_end, 0), min(args.t_start, d.T - 1),
                                 args.iters).astype(int))[::-1]
    z = torch.randn_like(y_z)                                # start at x_T
    L = float(K2.max()) or 1.0                               # ||A^T A||
    hist = []
    for i, t_cur in enumerate(grid):
        t_next = int(grid[i + 1]) if i + 1 < len(grid) else -1
        ab_t = d.alpha_bar[int(t_cur)]
        tt = torch.full((1,), int(t_cur), device=dev, dtype=torch.long)

        with torch.no_grad():
            eps = d.model(z, y_z, tt)
            if args.guidance > 0:
                eps_u = d.model(z, null, tt)
                eps = eps_u + args.guidance * (eps - eps_u)
            z0 = (z - (1 - ab_t).sqrt() * eps) / ab_t.sqrt()
            z0 = z0.clamp(-2.0, 4.0)

            # ---- data fidelity on the x0 estimate, in flux space ----
            x0 = d.to_flux(z0).float()
            if args.dc_exact:
                num = (torch.fft.rfft2(y_t) * Kt.conj()
                       + args.rho * torch.fft.rfft2(x0))
                x0 = torch.fft.irfft2(num / (K2t + args.rho), s=HW)
            else:
                for _ in range(args.dc_steps):
                    x0 = x0 - (args.dc_step_scale / L) * AT(A(x0) - y_t)
            if args.nonneg:
                x0 = x0.clamp(min=0.0)
            z0 = d.to_z(x0.float())               # fold back into the chain

            if t_next < 0:
                z = z0
                break
            ab_n = d.alpha_bar[t_next]
            sigma = (args.eta * ((1 - ab_n) / (1 - ab_t)).sqrt()
                     * (1 - ab_t / ab_n).sqrt())
            dir_c = (1 - ab_n - sigma ** 2).clamp(min=0).sqrt()
            z = ab_n.sqrt() * z0 + dir_c * eps
            if args.eta > 0:
                z = z + sigma * torch.randn_like(z)

        xf = d.to_flux(z0)[0, 0].cpu().numpy()
        r = float(np.linalg.norm(np.fft.irfft2(K * np.fft.rfft2(xf), s=HW) - y)
                  / max(np.linalg.norm(y), 1e-30))
        hist.append(r)
        if i % max(1, len(grid) // 10) == 0 or t_next < 0:
            print(f"  it {i:4d}/{len(grid)}  t={int(t_cur):4d}  "
                  f"||Ax-y||/||y||={r:.4f}  flux={xf.sum():.4e}", flush=True)

    return d.to_flux(z)[0, 0].cpu().numpy(), hist


# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True)
    p.add_argument("--truth", default=None)
    p.add_argument("--cond-ckpt", default="checkpoints_cond_diffusion/best.pt")
    p.add_argument("--psf-file", default="psf_true.fits")
    p.add_argument("--flux-scale", type=float, default=21.075)
    p.add_argument("--iters", type=int, default=60,
                   help="outer alternations (each = 1 prior step + 1 exact "
                        "data solve). Far fewer are needed than in a gradient "
                        "method because the data step is exact.")
    p.add_argument("--t-start", type=int, default=400)
    p.add_argument("--t-end", type=int, default=5)
    p.add_argument("--rho", type=float, default=1.0,
                   help="data/prior balance at the START. small = trust data")
    p.add_argument("--rho-end", type=float, default=None,
                   help="anneal rho to this by the last iteration "
                        "(default: same as --rho, i.e. constant)")
    p.add_argument("--guidance", type=float, default=1.5,
                   help="classifier-free guidance in the prior step")
    p.add_argument("--init", choices=["obs", "sample"], default="obs",
                   help="obs = start from y/flux_scale; sample = start from a "
                        "full conditional sample S(y)")
    p.add_argument("--mode", choices=["chain", "restart"], default="chain",
                   help="chain = follow ONE reverse trajectory x_T->..->x_0, "
                        "inserting data-fidelity steps between reverse steps "
                        "(the generative process supplemented by PnP). "
                        "restart = re-noise the current estimate to t and "
                        "jump to x0 each iteration (no trajectory carried).")
    p.add_argument("--dc-steps", type=int, default=1,
                   help="chain mode: gradient steps of 0.5||Ax-y||^2 applied "
                        "to the x0 estimate at each reverse step")
    p.add_argument("--dc-step-scale", type=float, default=1.0,
                   help="chain mode: gradient step size, in units of 1/||A^TA||")
    p.add_argument("--dc-exact", action="store_true",
                   help="chain mode: replace the gradient steps with the "
                        "EXACT prox (one Fourier solve, uses --rho)")
    p.add_argument("--eta", type=float, default=0.0,
                   help="chain mode: 0 = deterministic DDIM, 1 = ancestral")
    p.add_argument("--nonneg", action="store_true", default=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default="cond_pnp_out")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    d = ConditionalDenoiser(args.cond_ckpt)
    y_raw = fits.getdata(args.input).astype(np.float64)
    y = y_raw / args.flux_scale                      # sharp flux units
    kernel = fits.getdata(args.psf_file).astype(np.float64)
    K, K2 = make_otf(kernel, y.shape)

    print(f"alternating cond-diffusion <-> exact data solve")
    print(f"  iters={args.iters}  t {args.t_start}->{args.t_end}  "
          f"rho {args.rho}->{args.rho_end or args.rho}  guidance={args.guidance}")

    if args.mode == "chain":
        x, hist = run_chain(d, y_raw, y, K, K2, args)
        base = os.path.splitext(os.path.basename(args.input))[0]
        fits.PrimaryHDU(x.astype(np.float32)).writeto(
            os.path.join(args.out_dir, f"{base}_condpnp.fits"), overwrite=True)
        if args.truth:
            tr = fits.getdata(args.truth).astype(np.float64)
            sl = np.s_[4:-4, 4:-4]
            print(f"\n[result] flux(x)/flux(truth) = "
                  f"{x[sl].sum()/tr[sl].sum():.4f}")
            print(f"[result] max(x)/max(truth)   = {x.max()/tr.max():.4f}")
            print(f"[result] RMSE                = "
                  f"{np.sqrt(np.mean((x-tr)[sl]**2)):.4e}")
        fig, ax = plt.subplots(1, 4, figsize=(17.6, 4.4))
        show(ax[0], y, "blurry input y")
        show(ax[1], x, f"chain + data steps ({len(hist)} reverse steps)")
        show(ax[2], fits.getdata(args.truth).astype(np.float64)
             if args.truth else y, "true sharp" if args.truth else "")
        ax[3].semilogy(hist); ax[3].set_title("||Ax-y||/||y||", fontsize=9)
        ax[3].set_xlabel("reverse step"); ax[3].grid(alpha=.3)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out_dir, f"{base}_condpnp.png"), dpi=135)
        plt.close(fig)
        print(f"\nWrote {args.out_dir}/{base}_condpnp.fits")
        return

    if args.init == "sample":
        x = d.sample(y_raw, steps=200, guidance=args.guidance, seed=args.seed)
    else:
        x = y.copy()

    ts = np.unique(np.geomspace(max(args.t_start, 1), max(args.t_end, 1),
                                args.iters).astype(int))[::-1]
    rho_end = args.rho_end if args.rho_end is not None else args.rho
    rhos = np.geomspace(args.rho, rho_end, len(ts))
    hist = []
    for i, t in enumerate(ts):
        # ---- 1. PRIOR step: refine the CURRENT x, conditioned on y ----
        x0 = d.denoise(x, t=int(t), y_flux=y_raw, add_noise=True,
                       seed=args.seed + i)
        # ---- 2. DATA step: exact prox around x0 ----
        x = data_prox(x0, y, K, K2, float(rhos[i]))
        if args.nonneg:
            x = np.clip(x, 0, None)
        resid = float(np.linalg.norm(np.fft.irfft2(K * np.fft.rfft2(x),
                                                   s=y.shape) - y)
                      / max(np.linalg.norm(y), 1e-30))
        hist.append(resid)
        if i % max(1, len(ts) // 10) == 0 or i == len(ts) - 1:
            print(f"  it {i:4d}/{len(ts)}  t={int(t):4d}  rho={rhos[i]:.3g}  "
                  f"||Ax-y||/||y||={resid:.4f}  flux={x.sum():.4e}", flush=True)

    base = os.path.splitext(os.path.basename(args.input))[0]
    fits.PrimaryHDU(x.astype(np.float32)).writeto(
        os.path.join(args.out_dir, f"{base}_condpnp.fits"), overwrite=True)

    truth = None
    if args.truth:
        truth = fits.getdata(args.truth).astype(np.float64)
        sl = np.s_[4:-4, 4:-4]
        print(f"\n[result] flux(x)/flux(truth) = "
              f"{x[sl].sum()/truth[sl].sum():.4f}")
        print(f"[result] max(x)/max(truth)   = {x.max()/truth.max():.4f}")
        print(f"[result] RMSE                = "
              f"{np.sqrt(np.mean((x-truth)[sl]**2)):.4e}")

    n = 3 if truth is not None else 2
    fig, ax = plt.subplots(1, n + 1, figsize=(4.4 * (n + 1), 4.4))
    show(ax[0], y, "blurry input y")
    show(ax[1], x, f"cond-PnP alternation ({len(ts)} it)")
    if truth is not None:
        show(ax[2], truth, "true sharp")
    ax[-1].semilogy(hist); ax[-1].set_title("||Ax-y||/||y||", fontsize=9)
    ax[-1].set_xlabel("outer iteration"); ax[-1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, f"{base}_condpnp.png"), dpi=135)
    plt.close(fig)
    print(f"\nWrote {args.out_dir}/{base}_condpnp.fits")


if __name__ == "__main__":
    main()
