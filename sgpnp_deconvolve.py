"""
sgpnp_deconvolve.py

Stochastic Generative Plug-and-Play (SGPnP) deconvolution for the M31 star
patches, adapted from SGPnP/guided_diffusion/SGPnP_iteration.py
(SGPnP_Iterations, pnp_method="sgpnp_pgm" / "sgpnp_admm" / "sgpnp_dpir").

SELF-CONTAINED BY REQUEST: nothing is imported from the other scripts in
this directory. The architecture, asinh transform, diffusion schedule and
forward operator are all reimplemented here; the only thing reused is the
trained .pt checkpoint (and its sidecar _transform.json for the constants).

What SGPnP does differently
---------------------------
Ordinary PnP replaces x with a denoiser output; SGPnP keeps TWO separate
noise scales per iteration and uses the denoising RESIDUAL:

    sigma_cond_k    picks the diffusion timestep t (the "conditioning"
                    noise level the denoiser is asked to operate at)
    sigma_inject_k  EXTRA noise added to the iterate before denoising --
                    this is the "stochastic generative" part, which the
                    paper shows amounts to optimizing a Gaussian-smoothed
                    objective and helps escape strict saddle points

  PGM variant, per iteration k (upstream lines 269-300):
      z_k   = prox_{gamma_k * 0.5||Ax-y||^2}(x_k)          # data consistency
      x~    = sqrt(a_t) * (x_k + sigma_inject_k * eps)     # noise injection
      e_t   = model(x~, t)
      x0_t  = (x~ - sqrt(1-a_t) * e_t) / sqrt(a_t)         # Tweedie
      x_k+1 = z_k - prior_stepsize * (x_k - x0_t)          # RED-style residual

  Both schedules are geometric (np.logspace), and the data-consistency step
  size is  gamma_k = lamb * (sigma_cond_k / sigma_cond_K)^2, exactly as in
  deepinv/optim/dpir.py:get_SGPnP_params.

Adaptations required for this problem
-------------------------------------
1. Upstream works in [-1,1] image space. Star fields have a ~6000:1 dynamic
   range, so everything is done in the asinh "net" space the checkpoint was
   trained in (z = asinh(x/b)/A, then x_net = z/net_scale - 1), with the
   data-consistency step in LINEAR FLUX space where the PSF is linear.
2. Upstream matches sigma->timestep against a linear beta schedule it
   defines itself; here the schedule comes from the checkpoint (timesteps,
   linear betas) so the matching is against the actual trained noise levels.
3. The data-fidelity prox for a convolution is solved EXACTLY in Fourier
   ((gamma |K|^2 + 1) X = gamma conj(K) Y + V), so no inner CG is needed.
4. The blurry patch is divided by --flux-scale to reach sharp flux units.

Usage:
  python sgpnp_deconvolve.py \
      --blurry-dir patches/blurry/fits --sharp-dir patches/sharp/fits \
      --patch grid_00002_original.fits \
      --ckpt checkpoints/flat_cnn_stars_v3_best.pt \
      --psf-file psf_true.fits --method sgpnp_pgm --iters 300
"""

import argparse
import glob
import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm

from astropy.io import fits


# ============================================================================
# Model (reimplemented so the checkpoint loads without importing the trainer)
# ============================================================================
def sinusoidal_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0)
                      * torch.arange(half, device=t.device, dtype=torch.float32)
                      / half)
    args = t.float()[:, None] * freqs[None, :]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class FiLMBlock(nn.Module):
    def __init__(self, channels, dilation, t_dim):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3,
                              padding=dilation, dilation=dilation)
        self.norm = nn.GroupNorm(min(8, channels), channels)
        self.film = nn.Linear(t_dim, 2 * channels)

    def forward(self, x, t_emb):
        h = self.norm(self.conv(x))
        scale, shift = self.film(t_emb).chunk(2, dim=-1)
        h = h * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        return x + F.silu(h)


class FlatCNN(nn.Module):
    def __init__(self, in_channels=1, base=64,
                 dilations=(1, 2, 3, 4, 4, 3, 2, 1), t_dim=128):
        super().__init__()
        self.t_dim = t_dim
        self.t_mlp = nn.Sequential(nn.Linear(t_dim, t_dim * 2), nn.SiLU(),
                                   nn.Linear(t_dim * 2, t_dim))
        self.head = nn.Conv2d(in_channels, base, 3, padding=1)
        self.blocks = nn.ModuleList([FiLMBlock(base, d, t_dim)
                                     for d in dilations])
        self.tail = nn.Conv2d(base, in_channels, 3, padding=1)

    def forward(self, x, t):
        t_emb = self.t_mlp(sinusoidal_embedding(t, self.t_dim))
        h = self.head(x)
        for b in self.blocks:
            h = b(h, t_emb)
        return self.tail(h)


def load_checkpoint(ckpt_path, transform_json, device):
    """Returns (model, alpha_bars, transform_dict). Prefers EMA weights."""
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ck["config"]
    dil = tuple(cfg.get("dilations") or (1, 2, 3, 4, 4, 3, 2, 1))
    model = FlatCNN(1, cfg["base"], dil, 128).to(device)
    model.load_state_dict(ck.get("ema") or ck["model"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # linear beta schedule, matching how the checkpoint was trained
    T = cfg["timesteps"]
    betas = torch.linspace(1e-4, 0.02, T, dtype=torch.float64, device=device)
    alpha_bars = torch.cumprod(1.0 - betas, dim=0).float()

    with open(transform_json) as f:
        tr = json.load(f)
    print(f"[model] {ckpt_path}: base={cfg['base']}, T={T}, dilations={dil}, "
          f"weights={'EMA' if 'ema' in ck else 'raw'}")
    print(f"[model] transform b={tr['b']:.4g} A={tr['A']:.4g} "
          f"z_ceil={tr['z_ceil']} net_scale={tr.get('net_scale')}")
    return model, alpha_bars, tr


# ============================================================================
# asinh <-> flux (the space the checkpoint was trained in)
# ============================================================================
class Transform:
    def __init__(self, d):
        self.b, self.A = float(d["b"]), float(d["A"])
        self.z_floor, self.z_ceil = float(d["z_floor"]), float(d["z_ceil"])
        self.s = d.get("net_scale")
        self.s = None if self.s is None else float(self.s)

    def to_net(self, x):
        z = torch.asinh(x / self.b) / self.A
        z = z.clamp(self.z_floor, self.z_ceil)
        return z if self.s is None else z / self.s - 1.0

    def to_flux(self, xn):
        z = xn if self.s is None else (xn + 1.0) * self.s
        z = z.clamp(self.z_floor, self.z_ceil)
        return self.b * torch.sinh(z * self.A)

    @property
    def net_floor(self):
        return self.z_floor if self.s is None else self.z_floor / self.s - 1.0

    @property
    def net_ceil(self):
        return self.z_ceil if self.s is None else self.z_ceil / self.s - 1.0


# ============================================================================
# Forward operator: PSF convolution, with an EXACT Fourier data-fidelity prox
# ============================================================================
class ConvPhysics:
    """A x = k * x (circular).  prox solves
        argmin_x  gamma * 0.5||Ax - y||^2 + 0.5||x - v||^2
    exactly in Fourier:  X = (gamma conj(K) Y + V) / (gamma |K|^2 + 1)."""

    def __init__(self, kernel, shape, device):
        k = np.asarray(kernel, dtype=np.float64)
        k = k / k.sum()
        H, W = shape
        pad = np.zeros((H, W), dtype=np.float64)
        kh, kw = k.shape
        pad[:kh, :kw] = k
        pad = np.roll(pad, (-(kh // 2), -(kw // 2)), axis=(0, 1))  # centre at 0
        self.K = torch.fft.rfft2(torch.from_numpy(pad).float().to(device))
        self.K2 = (self.K.conj() * self.K).real

    def A(self, x):
        return torch.fft.irfft2(torch.fft.rfft2(x) * self.K, s=x.shape[-2:])

    def AT(self, x):
        return torch.fft.irfft2(torch.fft.rfft2(x) * self.K.conj(),
                                s=x.shape[-2:])

    def prox(self, v, y, gamma):
        num = gamma * torch.fft.rfft2(y) * self.K.conj() + torch.fft.rfft2(v)
        return torch.fft.irfft2(num / (gamma * self.K2 + 1.0), s=v.shape[-2:])


# ============================================================================
# SGPnP schedules (deepinv/optim/dpir.py: get_SGPnP_params)
# ============================================================================
def sgpnp_params(lamb, sc0, scK, si0, siK, n_iter):
    sigma_cond = np.logspace(np.log10(sc0), np.log10(scK), n_iter).astype(np.float32)
    sigma_inj = np.logspace(np.log10(si0), np.log10(siK), n_iter).astype(np.float32)
    stepsize = (sigma_cond / max(0.01, scK)) ** 2
    return sigma_cond, sigma_inj, lamb * stepsize


def sigma_timestep_matching(alpha_bars, sigma_cond):
    """Map each conditioning sigma to the timestep whose marginal SNR matches
    (upstream sigma_timestep_matching, against this checkpoint's schedule)."""
    sig = (((1 - alpha_bars) / alpha_bars).sqrt()).cpu().numpy()
    ts = [int(np.abs(sig - s).argmin()) for s in sigma_cond]
    return ts


# ============================================================================
# The SGPnP iteration
# ============================================================================
def sgpnp(y_flux, physics, model, alpha_bars, tr, args, device):
    H, W = y_flux.shape[-2:]
    sigma_cond, sigma_inj, gammas = sgpnp_params(
        args.lamb, args.sigma_cond_0, args.sigma_cond_K,
        args.sigma_inject_0, args.sigma_inject_K, args.iters)
    ts = sigma_timestep_matching(alpha_bars, sigma_cond)
    print(f"[sgpnp] method={args.method}  iters={args.iters}")
    print(f"[sgpnp] sigma_cond {sigma_cond[0]:.3g} -> {sigma_cond[-1]:.3g} "
          f"(t {ts[0]} -> {ts[-1]})")
    print(f"[sgpnp] sigma_inject {sigma_inj[0]:.3g} -> {sigma_inj[-1]:.3g}")
    print(f"[sgpnp] dc stepsize {gammas[0]:.3g} -> {gammas[-1]:.3g}")

    xk = y_flux.clone()                       # init at the observation
    zk = xk.clone()
    sk = torch.zeros_like(xk)
    hist = []
    log_every = max(1, args.iters // 10)

    for k in range(args.iters):
        t_idx = ts[k]
        at = alpha_bars[t_idx]
        tt = torch.full((1,), t_idx, device=device, dtype=torch.long)
        gamma = float(gammas[k])
        s_inj = float(sigma_inj[k])

        def denoise_net(x_net_in):
            """x~ = sqrt(at)*(x + s_inj*eps) -> model -> Tweedie x0."""
            noise = torch.randn_like(x_net_in)
            xt = at.sqrt() * (x_net_in + s_inj * noise)
            et = model(xt, tt)
            return (xt - (1 - at).sqrt() * et) / at.sqrt()

        if args.method == "sgpnp_pgm":
            dc = physics.prox(xk, y_flux, gamma)              # data consistency
            x0 = tr.to_flux(denoise_net(tr.to_net(xk)))       # prior step
            xk = dc - args.prior_stepsize * (xk - x0)         # RED-style update

        elif args.method == "sgpnp_dpir":
            dc = physics.prox(xk, y_flux, gamma)
            xk = tr.to_flux(denoise_net(tr.to_net(dc)))       # denoise the DC point

        elif args.method == "sgpnp_admm":
            xk = physics.prox(zk - sk, y_flux, gamma)
            zk = tr.to_flux(denoise_net(tr.to_net(xk + sk)))
            sk = sk + xk - zk

        else:
            raise ValueError(args.method)

        if args.nonneg:
            xk = xk.clamp(min=0.0)

        if k % log_every == 0 or k == args.iters - 1:
            d = float(0.5 * (physics.A(xk) - y_flux).pow(2).sum())
            hist.append(d)
            print(f"  it {k:4d}/{args.iters}  t={t_idx:4d}  "
                  f"s_cond={sigma_cond[k]:.3g}  s_inj={s_inj:.3g}  "
                  f"gamma={gamma:.3g}  0.5||Ax-y||^2={d:.4e}", flush=True)
    return (zk if args.method == "sgpnp_admm" else xk), hist


# ============================================================================
# Metrics + display (self-contained)
# ============================================================================
def sig_std(a, iters=5, k=3.0):
    a = np.asarray(a, np.float64).ravel().copy()
    for _ in range(iters):
        m, s = np.median(a), np.std(a)
        keep = np.abs(a - m) < k * s
        if keep.sum() in (0, a.size):
            break
        a = a[keep]
    return float(np.std(a))


def find_sources(img, nsigma=5.0, box=5, edge=4):
    """Local-maxima detection with a sub-pixel centre of mass."""
    from scipy.ndimage import maximum_filter, center_of_mass
    med = np.median(img)
    std = sig_std(img)
    thr = med + nsigma * std
    mx = maximum_filter(img, size=box)
    peaks = (img == mx) & (img > thr)
    H, W = img.shape
    r = box // 2
    out = []
    ys, xs = np.where(peaks)
    for y0, x0 in zip(ys, xs):
        if x0 < edge or x0 >= W - edge or y0 < edge or y0 >= H - edge:
            continue
        st = np.clip(img[y0 - r:y0 + r + 1, x0 - r:x0 + r + 1] - med, 0, None)
        if st.sum() <= 0:
            out.append((x0, y0)); continue
        cy, cx = center_of_mass(st)
        out.append((x0 - r + cx, y0 - r + cy))
    return np.asarray(out)


def match_catalogs(t_xy, r_xy, radius):
    pairs, used = [], set()
    for i, t in enumerate(t_xy):
        if len(r_xy) == 0:
            break
        d = np.hypot(r_xy[:, 0] - t[0], r_xy[:, 1] - t[1])
        j = int(np.argmin(d))
        if d[j] <= radius and j not in used:
            pairs.append((i, j)); used.add(j)
    return pairs


def show(ax, img, title):
    lw = max(sig_std(img), 1e-30)
    ax.imshow(img, origin="lower", cmap="gray",
              norm=AsinhNorm(linear_width=lw, vmin=float(img.min()),
                             vmax=float(img.max())))
    ax.set_title(title, fontsize=10)
    ax.axis("off")


# ============================================================================
# Main
# ============================================================================
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--blurry-dir", default="patches/blurry/fits")
    p.add_argument("--sharp-dir", default="patches/sharp/fits")
    p.add_argument("--patch", default="grid_00002_original.fits",
                   help="filename present in BOTH directories")
    p.add_argument("--n-patches", type=int, default=1,
                   help=">1: run the first N matching patches and report medians")
    p.add_argument("--ckpt", default="checkpoints/flat_cnn_stars_v3_best.pt")
    p.add_argument("--transform-json",
                   default="checkpoints/flat_cnn_stars_v3_transform.json")
    p.add_argument("--psf-file", default="psf_true.fits")
    p.add_argument("--flux-scale", type=float, default=21.69)
    p.add_argument("--method", default="sgpnp_pgm",
                   choices=["sgpnp_pgm", "sgpnp_dpir", "sgpnp_admm"])
    p.add_argument("--iters", type=int, default=300)
    p.add_argument("--lamb", type=float, default=1.0,
                   help="data-consistency step scale (upstream hyperparam1)")
    p.add_argument("--prior-stepsize", type=float, default=0.3,
                   help="weight on the denoising residual (upstream hyperparam2)")
    p.add_argument("--sigma-cond-0", type=float, default=2.0,
                   help="conditioning noise level at iter 0 (net-space units)")
    p.add_argument("--sigma-cond-K", type=float, default=0.05)
    p.add_argument("--sigma-inject-0", type=float, default=0.5,
                   help="injected noise at iter 0 -- the 'stochastic' part; "
                        "set both inject values ~0 to recover deterministic "
                        "SDPnP")
    p.add_argument("--sigma-inject-K", type=float, default=0.01)
    p.add_argument("--nonneg", action="store_true", default=True)
    p.add_argument("--match-radius", type=float, default=2.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default="sgpnp_out")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, alpha_bars, trd = load_checkpoint(args.ckpt, args.transform_json,
                                             device)
    tr = Transform(trd)
    kernel = fits.getdata(args.psf_file).astype(np.float64)

    if args.n_patches > 1:
        names = [os.path.basename(f) for f in
                 sorted(glob.glob(os.path.join(args.blurry_dir, "grid_*_original.fits")))]
        names = [n for n in names
                 if os.path.exists(os.path.join(args.sharp_dir, n))][:args.n_patches]
    else:
        names = [args.patch]

    rows = []
    for name in names:
        y_np = fits.getdata(os.path.join(args.blurry_dir, name)
                            ).astype(np.float32) / args.flux_scale
        truth = fits.getdata(os.path.join(args.sharp_dir, name)).astype(np.float64)
        y = torch.from_numpy(y_np)[None, None].to(device)
        physics = ConvPhysics(kernel, y_np.shape, device)

        x, hist = sgpnp(y, physics, model, alpha_bars, tr, args, device)
        xn = x[0, 0].detach().cpu().numpy().astype(np.float64)

        t_xy = find_sources(truth)
        r_xy = find_sources(xn)
        pairs = match_catalogs(t_xy, r_xy, args.match_radius)
        comp = len(pairs) / max(len(t_xy), 1)
        spur = (len(r_xy) - len(pairs)) / max(len(r_xy), 1)
        sl = np.s_[4:-4, 4:-4]
        row = dict(name=name, comp=comp, spur=spur,
                   flux=xn[sl].sum() / max(truth[sl].sum(), 1e-30),
                   mx=xn.max() / max(truth.max(), 1e-30),
                   rmse=float(np.sqrt(np.mean((xn - truth)[sl] ** 2))))
        rows.append(row)
        print(f"\n[{name}] completeness {comp:.1%}  spurious {spur:.1%}  "
              f"flux {row['flux']:.3f}  max/truth {row['mx']:.3f}  "
              f"RMSE {row['rmse']:.3e}")

        base = os.path.splitext(name)[0]
        fits.PrimaryHDU(xn.astype(np.float32)).writeto(
            os.path.join(args.out_dir, f"{base}_sgpnp.fits"), overwrite=True)
        fig, ax = plt.subplots(1, 4, figsize=(17, 4.4))
        show(ax[0], y_np, "blurry input y")
        show(ax[1], xn, f"{args.method} ({args.iters} it)")
        show(ax[2], truth, "true sharp")
        ax[3].semilogy(hist); ax[3].set_title("0.5||Ax-y||^2", fontsize=9)
        ax[3].set_xlabel("logged iteration")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out_dir, f"{base}_sgpnp.png"), dpi=135)
        plt.close(fig)

    if len(rows) > 1:
        print(f"\n=== median over {len(rows)} patches ===")
        for k in ("comp", "spur", "flux", "mx", "rmse"):
            print(f"  {k:6s} {np.median([r[k] for r in rows]):.4g}")
    print(f"\nWrote outputs to {args.out_dir}/")


if __name__ == "__main__":
    main()
