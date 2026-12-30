"""
graikos_deconv.py

Deconvolution via Graikos et al., "Diffusion Models as Plug-and-Play Priors"
(NeurIPS 2022), Algorithm 1 -- as an alternative arm to the proximal
PnP-PGD in deconv_diffusion_pnp.py.

THIS IS NOT A PROXIMAL METHOD. There is no prox operator, no SCICO, no PGM,
no Lipschitz step size. The diffusion model is used as a differentiable LOSS
TERM whose gradient is backpropagated through the frozen network:

    L(z) = w * || eps - eps_theta(z_t, t) ||^2   +   (1/2 sigma^2) || y - C x ||^2
                    \_______ prior R(z) _______/       \____ data fidelity f(z) ___/

    z_t = sqrt(abar_t) * z + sqrt(1 - abar_t) * eps,   eps ~ N(0, I)   [fresh each step]
    x   = transform.net_to_flux(z)

    z <- z - lambda * grad_z [ w*R(z) + f(z) ]        (Adam in practice)

with t annealed from t_start down to t_end over the run (coarse -> fine).

WHY z AND NOT FLUX
------------------
The DDPM models a density over NET space. If you optimize in flux space you
are optimizing the pushforward, and strictly owe a log|det d z/d x| term
(Graikos, end of section 2.2). Optimizing z avoids this. The data term then
picks up the transform Jacobian (d x/d z ~ cosh, large at bright stars) via
autograd, which is desirable: data fidelity gets amplified exactly at the
bright isolated sources that the prior tends to suppress.

THREE SILENT FAILURE MODES THIS SCRIPT GUARDS AGAINST
-----------------------------------------------------
1. transform.to_net / net_to_flux implemented with numpy -> graph breaks.
   Checked at startup (--selftest, on by default).
2. schedule.denoise_x0 is @torch.no_grad() -> zero prior gradient. We call
   model(x_t, t) directly and never touch denoise_x0.
3. w_prior too small looks identical to a broken prior gradient. The
   startup self-test asserts grad_z R is not identically zero, and the run
   logs ||grad R|| and ||grad f|| separately so you can see the ratio.

CONDITIONAL PRIOR
-----------------
--cond-channel makes the prior p(z | y_blur) instead of p(z), by
concatenating the flux-corrected, asinh-transformed blurry observation as a
second input channel (matching train_conditional_diffusion.py). The Graikos
derivation is unchanged; the eps-loss is now a bound on the conditional NLL.
Use this arm if spurious-source rate is the metric you care about.

USAGE
-----
  # baseline, unconditional prior
  python graikos_deconv.py \
      --input convcheck/grid_00002_original_conv.fits \
      --truth patches/sharp/fits/grid_00002_original.fits \
      --psf-sigma 2.0 --maxiter 1000 --w-prior 1.0

  # find the weighting first: 50 iters, log every step, read the grad ratio
  python graikos_deconv.py --input ... --maxiter 50 --log-every 1

  # conditional prior
  python graikos_deconv.py --input ... \
      --ckpt checkpoints/cond_stars_v1.pt \
      --transform-json checkpoints/cond_stars_v1_transform.json \
      --cond-channel
"""

import argparse
import os

import numpy as np
import torch
import torch.nn.functional as Fnn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm

from pnp_deconvolve import load_model


# ----------------------------------------------------------------------------
# I/O (same conventions as deconv_diffusion_pnp.py)
# ----------------------------------------------------------------------------
def load_image(path):
    if path.endswith(".npy"):
        a = np.load(path)
    else:
        from astropy.io import fits
        a = fits.getdata(path)
    a = np.nan_to_num(np.asarray(a, dtype=np.float32).squeeze())
    if a.ndim != 2:
        raise ValueError(f"expected 2-D image, got {a.shape}")
    return a


def gaussian_kernel(sigma, truncate=4.0):
    r = max(1, int(truncate * sigma + 0.5))
    ax = np.arange(-r, r + 1)
    xx, yy = np.meshgrid(ax, ax)
    k = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    return (k / k.sum()).astype(np.float32)


def estimate_noise_sigma(img, iters=5, k=3.0):
    """Sigma-clipped std of the observation -- the sigma in the L2 data term."""
    a = np.asarray(img, np.float64).ravel().copy()
    for _ in range(iters):
        m, s = np.median(a), np.std(a)
        keep = np.abs(a - m) < k * s
        if keep.sum() in (0, a.size):
            break
        a = a[keep]
    return float(np.std(a))


# ----------------------------------------------------------------------------
# The differentiable diffusion energy
# ----------------------------------------------------------------------------
class DiffusionEnergy:
    """The frozen DDPM exposed as a differentiable regularizer R(z).

    Deliberately does NOT reuse DiffusionDenoiser: that class is @torch.no_grad
    throughout and returns numpy, both of which are fatal here.
    """

    def __init__(self, ckpt, transform_json, device):
        self.device = device
        (self.model, self.schedule,
         self.transform, self.cfg) = load_model(ckpt, transform_json, device)
        self.T = int(self.cfg["timesteps"])
        self.model.eval()
        # Freeze the WEIGHTS. This does not block gradients w.r.t. the INPUT,
        # which is the only gradient we want.
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.alpha_bars = self.schedule.alpha_bars.to(device)

    # -- the network call ------------------------------------------------------
    def eps_pred(self, z_t, t, cond=None):
        """eps_theta(z_t, t). Called directly: do NOT route through
        schedule.denoise_x0, which is no_grad and would silently zero the
        prior gradient."""
        tb = torch.full((z_t.shape[0],), int(t),
                        device=z_t.device, dtype=torch.long)
        inp = z_t if cond is None else torch.cat([z_t, cond], dim=1)
        return self.model(inp, tb)

    # -- the regularizer -------------------------------------------------------
    def prior_loss(self, z, t, n_eps=1, cond=None):
        """R(z) = E_eps || eps - eps_theta(sqrt(abar) z + sqrt(1-abar) eps, t) ||^2

        Squared L2 (sum, not mean) to match Eq. 12, so that R and the data
        term scale the same way with pixel count and w_prior is meaningful.
        n_eps > 1 averages several eps draws to cut the Monte Carlo variance
        of this single-sample estimator; cost is linear.
        """
        ab = self.alpha_bars[int(t)]
        total = z.new_zeros(())
        for _ in range(n_eps):
            eps = torch.randn_like(z)
            z_t = ab.sqrt() * z + (1.0 - ab).sqrt() * eps
            eps_hat = self.eps_pred(z_t, t, cond)
            total = total + (eps - eps_hat).pow(2).sum()
        return total / n_eps

    # -- schedule reporting ----------------------------------------------------
    def noise_level(self, t):
        ab = float(self.alpha_bars[int(t)])
        return (1 - ab) ** 0.5, ab ** 0.5


# ----------------------------------------------------------------------------
# Data fidelity
# ----------------------------------------------------------------------------
def make_forward(psf_np, device):
    """C as a torch conv. F.conv2d is CROSS-correlation, so flip the kernel to
    get a true convolution. Irrelevant for a symmetric Gaussian, wrong for a
    measured PSF from estimate_psf.py."""
    k = torch.from_numpy(np.ascontiguousarray(psf_np, dtype=np.float32))
    k = k.flip(-1).flip(-2)[None, None].to(device)
    pad = (k.shape[-1] // 2, k.shape[-1] // 2,
           k.shape[-2] // 2, k.shape[-2] // 2)

    def C(x):
        return Fnn.conv2d(Fnn.pad(x, pad, mode="reflect"), k)
    return C


def data_loss(x_flux, y, C, sigma_n):
    """(1/2 sigma^2) || y - C x ||^2 -- i.e. -log c(x, y) for Gaussian noise."""
    return 0.5 * (C(x_flux) - y).pow(2).sum() / (sigma_n ** 2)


# ----------------------------------------------------------------------------
# Annealing schedule for t
# ----------------------------------------------------------------------------
def build_t_schedule(t_start, t_end, maxiter, mode="geometric"):
    t_start = max(int(t_start), 1)
    t_end = max(int(t_end), 0)
    if mode == "linear":
        ts = np.linspace(t_start, t_end, maxiter)
    else:
        ts = np.geomspace(t_start, max(t_end, 1), maxiter)
    return np.clip(np.round(ts).astype(int), 0, None)


# ----------------------------------------------------------------------------
# Self-tests -- run these before trusting any output
# ----------------------------------------------------------------------------
def selftest_transform(transform, device):
    """Is the transform differentiable? A numpy round-trip inside to_net or
    net_to_flux breaks the graph and you get a silently zero data gradient."""
    z = torch.zeros(1, 1, 8, 8, device=device, requires_grad=True)
    try:
        x = transform.net_to_flux(z)
        g = torch.autograd.grad(x.sum(), z, allow_unused=True)[0]
    except Exception as e:
        raise RuntimeError(
            f"transform.net_to_flux is not autograd-safe: {e}\n"
            "It must be built from torch ops end to end.") from e
    if g is None or not torch.isfinite(g).all():
        raise RuntimeError(
            "transform.net_to_flux produced no/invalid gradient. Check for a "
            ".numpy() or .item() call inside it.")
    return float(g.abs().mean())


def selftest_prior_gradient(energy, z0, t, cond=None):
    """Is grad_z R nonzero? If denoise-path code sneaks a no_grad in, or the
    model was loaded with requires_grad off in the wrong place, this is zero
    and the whole run silently degenerates to plain least squares."""
    z = z0.detach().clone().requires_grad_(True)
    R = energy.prior_loss(z, t, n_eps=1, cond=cond)
    g = torch.autograd.grad(R, z, allow_unused=True)[0]
    if g is None:
        raise RuntimeError(
            "grad_z R is None -- the prior is disconnected from z. Most "
            "likely eps_pred is running under torch.no_grad().")
    gn = float(g.norm())
    if gn == 0.0 or not np.isfinite(gn):
        raise RuntimeError(
            f"grad_z R has norm {gn} -- the prior contributes nothing. Check "
            "that model.eval() was not paired with a no_grad context, and "
            "that model(inp, t) is the correct forward signature.")
    return gn


# ----------------------------------------------------------------------------
# Display
# ----------------------------------------------------------------------------
def _sig_std(a, iters=5, k=3.0):
    a = np.asarray(a, np.float64).ravel().copy()
    for _ in range(iters):
        m, s = np.median(a), np.std(a)
        keep = np.abs(a - m) < k * s
        if keep.sum() in (0, a.size):
            break
        a = a[keep]
    return float(np.std(a))


def show(ax, img, title):
    lw = max(_sig_std(img), 1e-30)
    ax.imshow(img, origin="lower", cmap="gray",
              norm=AsinhNorm(linear_width=lw, vmin=float(img.min()),
                             vmax=float(img.max())))
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def concentration(img, thresh_nsigma=5.0, r=3):
    """Same metric as denoise_probe.py: 1.0 = perfect point source."""
    try:
        from photutils.detection import find_peaks
        from astropy.stats import sigma_clipped_stats
    except ImportError:
        return np.nan, 0
    _, med, std = sigma_clipped_stats(img, sigma=3.0)
    tbl = find_peaks(img, threshold=med + thresh_nsigma * std, box_size=5)
    if tbl is None or len(tbl) == 0:
        return np.nan, 0
    H, W = img.shape
    vals = []
    for row in tbl:
        x0, y0 = int(row["x_peak"]), int(row["y_peak"])
        if r <= x0 < W - r and r <= y0 < H - r:
            st = img[y0 - r:y0 + r + 1, x0 - r:x0 + r + 1]
            s = st.sum()
            if s > 0:
                vals.append(st[r, r] / s)
    return (float(np.median(vals)) if vals else np.nan), len(vals)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(
        description="Graikos et al. Algorithm 1 deconvolution (differentiable "
                    "diffusion prior + L2 data fidelity, joint gradient descent)")
    p.add_argument("--input", required=True, help="blurry observation .fits/.npy")
    p.add_argument("--truth", default=None, help="optional sharp reference")
    p.add_argument("--ckpt", default="checkpoints/flat_cnn_stars_v2.pt")
    p.add_argument("--transform-json",
                   default="checkpoints/flat_cnn_stars_v2_transform.json")

    # forward model
    p.add_argument("--psf-sigma", type=float, default=1.0)
    p.add_argument("--psf-file", default=None)
    p.add_argument("--flux-scale", type=float, default=20.226645,
                   help="divide y by this (un-normalized kernel correction)")
    p.add_argument("--noise-sigma", type=float, default=None,
                   help="observation noise sigma for the data term; "
                        "default = sigma-clipped std of y")

    # the two knobs that actually matter
    p.add_argument("--w-prior", type=float, default=1.0,
                   help="weight on the diffusion regularizer. THE knob. "
                        "Aim for ||grad R|| ~ 0.1-0.3 x ||grad f||.")
    p.add_argument("--lr", type=float, default=1e-2, help="Adam step size")

    # annealing
    p.add_argument("--t-start", type=int, default=None,
                   help="starting timestep (default T//2). T-1 injects ~98%% "
                        "noise and discards the initialization -- only use it "
                        "if you also init from noise.")
    p.add_argument("--t-end", type=int, default=5)
    p.add_argument("--t-schedule", choices=["geometric", "linear"],
                   default="geometric")
    p.add_argument("--maxiter", type=int, default=1000)
    p.add_argument("--n-eps", type=int, default=1,
                   help="eps draws averaged per step (variance reduction)")

    # options
    p.add_argument("--init", choices=["obs", "noise"], default="obs",
                   help="init z from the observation (few steps needed) or "
                        "from N(0,I) as in the paper (many steps needed)")
    p.add_argument("--cond-channel", action="store_true",
                   help="conditional prior: concat the transformed blurry "
                        "observation as a second input channel")
    p.add_argument("--nonneg", action="store_true",
                   help="project z >= 0 each step (flux >= 0, since asinh is "
                        "monotone with asinh(0)=0)")
    p.add_argument("--no-selftest", dest="selftest", action="store_false")
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default="graikos_out")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- model + transform --------------------------------------------------
    energy = DiffusionEnergy(args.ckpt, args.transform_json, device)
    transform, T = energy.transform, energy.T
    t_start = args.t_start if args.t_start is not None else T // 2

    # ---- data ---------------------------------------------------------------
    y_np = load_image(args.input).astype(np.float32) / args.flux_scale
    psf = load_image(args.psf_file) if args.psf_file else gaussian_kernel(args.psf_sigma)
    psf = (psf / psf.sum()).astype(np.float32)
    sigma_n = args.noise_sigma or estimate_noise_sigma(y_np)
    if sigma_n <= 0:
        raise RuntimeError("noise sigma estimated as <= 0; pass --noise-sigma")

    y = torch.from_numpy(y_np)[None, None].to(device)
    C = make_forward(psf, device)

    # ---- conditioning channel ----------------------------------------------
    cond = None
    if args.cond_channel:
        with torch.no_grad():
            cond = transform.to_net(y).detach()
        print(f"[cond] conditioning channel: transformed y, "
              f"range [{float(cond.min()):.3f}, {float(cond.max()):.3f}]")

    # ---- initialization -----------------------------------------------------
    with torch.no_grad():
        if args.init == "obs":
            z0 = transform.to_net(y).detach().clone()
        else:
            z0 = torch.randn_like(y)
    z = z0.clone().requires_grad_(True)

    # ---- self-tests ---------------------------------------------------------
    print(f"Input {args.input}  shape {tuple(y_np.shape)}")
    print(f"  flux(y)/{args.flux_scale} = {y_np.sum():.4e}   "
          f"noise sigma = {sigma_n:.4e}")
    print(f"Model: T={T}, prior={'conditional' if cond is not None else 'unconditional'}")
    if args.selftest:
        jm = selftest_transform(transform, device)
        gn = selftest_prior_gradient(energy, z0, t_start, cond)
        print(f"[selftest] transform autograd OK "
              f"(mean |dx/dz| at z=0: {jm:.4e})")
        print(f"[selftest] grad_z R nonzero OK (||grad R|| = {gn:.4e} at t={t_start})")

    # ---- schedule -----------------------------------------------------------
    ts = build_t_schedule(t_start, args.t_end, args.maxiter, args.t_schedule)
    n0, s0 = energy.noise_level(ts[0])
    n1, s1 = energy.noise_level(ts[-1])
    print(f"Anneal: t {ts[0]} -> {ts[-1]} ({args.t_schedule}) over {args.maxiter} iters")
    print(f"  start: injects noise std {n0:.3f}, keeps signal {s0:.3f}")
    print(f"  end:   injects noise std {n1:.3f}, keeps signal {s1:.3f}")
    print(f"Objective: {args.w_prior} * R(z) + (1/2 sigma^2)||y - Cx||^2, "
          f"Adam lr={args.lr}\n")

    # ---- the loop -----------------------------------------------------------
    opt = torch.optim.Adam([z], lr=args.lr)
    hist = {"it": [], "R": [], "f": [], "gR": [], "gf": [], "ratio": []}

    print(f"{'it':>6}{'t':>6}{'R(z)':>12}{'f(z)':>12}"
          f"{'|gR|':>11}{'|gf|':>11}{'w|gR|/|gf|':>12}")
    for i in range(args.maxiter):
        t = int(ts[i])
        log_now = (i % args.log_every == 0) or (i == args.maxiter - 1)

        opt.zero_grad(set_to_none=True)
        R = energy.prior_loss(z, t, n_eps=args.n_eps, cond=cond)
        x_flux = transform.net_to_flux(z)
        f = data_loss(x_flux, y, C, sigma_n)

        if log_now:
            gR = torch.autograd.grad(R, z, retain_graph=True)[0]
            gf = torch.autograd.grad(f, z)[0]
            z.grad = args.w_prior * gR + gf
            nR, nf = float(gR.norm()), float(gf.norm())
            ratio = args.w_prior * nR / max(nf, 1e-30)
            hist["it"].append(i); hist["R"].append(float(R))
            hist["f"].append(float(f)); hist["gR"].append(nR)
            hist["gf"].append(nf); hist["ratio"].append(ratio)
            print(f"{i:6d}{t:6d}{float(R):12.4e}{float(f):12.4e}"
                  f"{nR:11.3e}{nf:11.3e}{ratio:12.3f}")
        else:
            (args.w_prior * R + f).backward()

        opt.step()
        if args.nonneg:
            with torch.no_grad():
                z.clamp_(min=0.0, max=float(transform.net_ceil))
        else:
            with torch.no_grad():
                z.clamp_(float(transform.net_floor), float(transform.net_ceil))

    # ---- results ------------------------------------------------------------
    with torch.no_grad():
        x = transform.net_to_flux(z)[0, 0].cpu().numpy().astype(np.float64)

    base = os.path.splitext(os.path.basename(args.input))[0]
    from astropy.io import fits as afits
    afits.PrimaryHDU(x.astype(np.float32)).writeto(
        os.path.join(args.out_dir, f"{base}_graikos.fits"), overwrite=True)
    np.save(os.path.join(args.out_dir, f"{base}_graikos.npy"), x.astype(np.float32))

    with torch.no_grad():
        res = float((C(torch.from_numpy(x.astype(np.float32))[None, None].to(device)) - y).norm()
                    / max(float(y.norm()), 1e-30))
    c_out, n_out = concentration(x)
    print(f"\n[result] ||Cx - y|| / ||y||   = {res:.4f}")
    print(f"[result] concentration       = {c_out:.3f} over {n_out} sources")
    print(f"[result] flux(x)             = {x.sum():.4e}")

    truth = None
    if args.truth:
        truth = load_image(args.truth).astype(np.float64)
        c_t, n_t = concentration(truth)
        print(f"[result] flux(x)/flux(truth) = {x.sum()/max(truth.sum(),1e-30):.4f}")
        print(f"[result] RMSE(x, truth)      = {float(np.sqrt(np.mean((x-truth)**2))):.4e}")
        print(f"[result] truth concentration = {c_t:.3f} over {n_t} sources")

    # ---- figure -------------------------------------------------------------
    npan = 3 if truth is not None else 2
    fig, ax = plt.subplots(1, npan + 1, figsize=(4 * (npan + 1), 4))
    show(ax[0], y_np, "blurry input y")
    show(ax[1], x, f"Graikos deconv\n({args.maxiter} it, t {ts[0]}->{ts[-1]}, "
                   f"w={args.w_prior})\nconc={c_out:.3f}")
    if truth is not None:
        show(ax[2], truth, "true sharp")
    a = ax[-1]
    a.semilogy(hist["it"], hist["gf"], label="|grad f| (data)")
    a.semilogy(hist["it"], [args.w_prior * g for g in hist["gR"]],
               label="w|grad R| (prior)")
    a.set_xlabel("iteration"); a.set_title("gradient magnitudes", fontsize=9)
    a.legend(fontsize=7)
    fig.tight_layout()
    png = os.path.join(args.out_dir, f"{base}_graikos.png")
    fig.savefig(png, dpi=140)
    plt.close(fig)

    np.savez(os.path.join(args.out_dir, f"{base}_graikos_hist.npz"), **hist)
    print(f"\nWrote {os.path.join(args.out_dir, base + '_graikos.fits')}")
    print(f"Wrote {png}")


if __name__ == "__main__":
    main()