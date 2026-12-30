"""
dps_deconvolve.py

Diffusion Posterior Sampling deconvolution for the M31 star-field patches,
porting the algorithm of Spagnoletti et al. 2024 (arXiv:2411.19158) -- which
is DPS, Chung et al. 2022 (arXiv:2209.14687) -- onto the LOCAL diffusion
models in this repo. The paper's own code is built around OpenAI's
guided-diffusion UNet at 256 px with redshift/pixel-scale resizing inside
the operator A; none of that transfers, so this file reimplements the
sampler itself, which is model-agnostic:

    for t = T-1 .. 0:
        eps_hat  = model(x_t, t)
        x0_hat   = (x_t - sqrt(1 - abar_t) * eps_hat) / sqrt(abar_t)  (Tweedie)
        x_{t-1}' = DDPM ancestral step from (x_t, eps_hat)
        x_{t-1}  = x_{t-1}' - zeta * grad_{x_t} || y - A(x0_hat) ||_2

This works with EITHER checkpoint format in this repo (auto-detected):

  * flat_cnn_diffusion.py checkpoints (flat_cnn_stars.pt): FlatCNN trained
    directly in asinh z-space, linear-beta Schedule (default T=300).
  * train_sharp_prior.py checkpoints (checkpoints_prior/best.pt): UNetEps
    trained in [-1,1] net space (affine over z), cosine schedule, T=1000.

The forward model runs in LINEAR flux and carries the flux calibration
explicitly -- this is the fix for the "factor ~5" flux problem: nothing is
divided out of y and nothing is rescaled after the fact; x_hat comes out
natively in SHARP flux units:

    A(x) = alpha * (psf * x) + sky

    alpha : exposure factor blurry/sharp. Theil-Sen over 300 patch pairs:
            21.105 (the un-normalized kernel sum ~21.8 is the same story).
    sky   : additive per-pixel pedestal present only in the blurry frames
            (sharp patches are zero-floored). Same fit: 2.50e-5 / px.

x0_hat lives in model space; it crosses to flux through the exact
AsinhTransform constants stored in the checkpoint, so training and
inference cannot disagree.

NOTE on expectations: DPS quality is bounded by the prior. The current
flat_cnn_stars.pt samples pure noise unconditionally, so reconstructions
with it will be correspondingly rough; the script needs no changes when a
better prior (e.g. train_sharp_prior.py) is dropped in.

Usage (from ~/noir_ml/mycode):
  python dps_deconvolve.py \
      --ckpt flat_cnn_stars.pt \
      --input patches/blurry/fits/grid_00002_original.fits \
      --truth patches/sharp/fits/grid_00002_original.fits \
      --psf-file psf_measured.fits --out-dir dps_out

  # posterior mean + per-pixel std over 8 samples (the paper's
  # variance-based hallucination check):
  python dps_deconvolve.py ... --n-samples 8
"""

import argparse
import math
import os

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from astropy.io import fits as afits

from astro_transforms import AsinhTransform
from flat_cnn_diffusion import FlatCNN, Schedule
from pnp_deconvolve import PSFOperator, gaussian_kernel, show


# Global flux calibration, Theil-Sen fit over 300 *_original patch pairs:
#   blurry_sum = ALPHA * sharp_sum + 4096 * SKY_PER_PX
ALPHA_DEFAULT = 21.105
SKY_DEFAULT = 2.501e-5


def _sigma_clipped_std(a, iters=5, k=3.0):
    a = np.asarray(a, dtype=np.float64).ravel().copy()
    for _ in range(iters):
        med, std = np.median(a), np.std(a)
        keep = np.abs(a - med) < k * std
        if keep.sum() in (0, a.size):
            break
        a = a[keep]
    return float(np.std(a))


# ----------------------------------------------------------------------------
# Model-space <-> flux seam
# ----------------------------------------------------------------------------
class FluxSeam:
    """Model space <-> linear flux, via the linear map z = ka * x + kb.

    FlatCNN legacy checkpoints (raw z):      ka = 1,         kb = 0
    FlatCNN with net_scale s (x = z/s - 1):  ka = s,         kb = s
    UNetEps ([-1,1] onto [z_lo, z_hi]):      ka = span/2,    kb = mid
    """

    def __init__(self, transform: AsinhTransform, ka: float, kb: float,
                 z_lo: float, z_hi: float):
        self.t = transform
        self.ka, self.kb = ka, kb
        self.z_lo, self.z_hi = z_lo, z_hi

    def model_to_flux(self, x: torch.Tensor) -> torch.Tensor:
        z = self.ka * x + self.kb
        # Clamp to the trained range: sinh explodes outside it and values
        # beyond it are off-manifold anyway. STRAIGHT-THROUGH form: the
        # forward value is clamped, but the gradient passes through
        # unclamped -- a hard clamp would zero the DPS guidance for every
        # out-of-range pixel (early in the chain that is most of them),
        # leaving the likelihood unable to pull them back on-manifold.
        z = z + (z.clamp(self.z_lo, self.z_hi) - z).detach()
        return self.t.b * torch.sinh(z * self.t.A)


# ----------------------------------------------------------------------------
# Checkpoint loading (both repo formats)
# ----------------------------------------------------------------------------
def load_prior(ckpt_path: str, device: torch.device):
    """Returns (model, alpha_bar, seam, T, label)."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    if "config" in ckpt:                       # flat_cnn_diffusion.py format
        cfg = ckpt["config"]
        if cfg.get("transform") is None:
            raise ValueError(f"{ckpt_path} has no transform constants -- "
                             "was this the MNIST model?")
        model = FlatCNN(in_channels=1, base=cfg["base"], t_dim=128).to(device)
        model.load_state_dict(ckpt["model"])
        T = cfg["timesteps"]
        alpha_bar = Schedule(timesteps=T, device=device).alpha_bars
        transform = AsinhTransform.from_dict(cfg["transform"])
        s = transform.net_scale
        ka, kb = (1.0, 0.0) if s is None else (s, s)
        seam = FluxSeam(transform, ka=ka, kb=kb,
                        z_lo=transform.z_floor, z_hi=transform.z_ceil)
        label = (f"FlatCNN (base={cfg['base']}, linear schedule, T={T}, "
                 f"{'raw z' if s is None else f'net_scale={s}'})")

    elif "arch" in ckpt:                       # train_sharp_prior.py format
        from train_sharp_prior import UNetEps, cosine_alpha_bar
        model = UNetEps(**ckpt["arch"]).to(device)
        model.load_state_dict(ckpt.get("ema_state", ckpt["model_state"]))
        T = ckpt["diffusion"]["timesteps"]
        alpha_bar = cosine_alpha_bar(T).to(device)
        transform = AsinhTransform.from_dict(ckpt["transform"])
        na = ckpt["net_affine"]
        if "ka" in na:                       # net_scale convention
            ka, kb = na["ka"], na["kb"]
            z_lo, z_hi = transform.z_floor, transform.z_ceil
        else:                                # old [-1,1] min-max convention
            z_lo, z_hi = na["z_lo"], na["z_hi"]
            ka, kb = 0.5 * (z_hi - z_lo), 0.5 * (z_hi + z_lo)
        seam = FluxSeam(transform, ka=ka, kb=kb, z_lo=z_lo, z_hi=z_hi)
        label = f"UNetEps (cosine schedule, T={T})"

    else:
        raise ValueError(f"unrecognized checkpoint format: {ckpt_path}")

    model.eval()
    return model, alpha_bar, seam, T, label


# ----------------------------------------------------------------------------
# DPS sampler
# ----------------------------------------------------------------------------
def dps_sample(model, alpha_bar, seam: FluxSeam, y, op: PSFOperator,
               alpha: float, sky: float, zeta: float, steps: int,
               device, mask=None, verbose=True):
    """One DPS posterior sample. y: (1,1,H,W) blurry flux. Returns flux."""
    T = alpha_bar.shape[0]
    steps = min(steps, T)
    ts = np.unique(np.linspace(0, T - 1, steps).astype(int))[::-1]
    log_every = max(1, len(ts) // 6)
    if mask is None:
        mask = torch.ones_like(y)
    H, W = y.shape[-2:]

    x = torch.randn(1, 1, H, W, device=device)
    for i, t_cur in enumerate(ts):
        t_next = int(ts[i + 1]) if i + 1 < len(ts) else -1
        ab_t = alpha_bar[t_cur]
        ab_n = (alpha_bar[t_next] if t_next >= 0
                else torch.tensor(1.0, device=device))

        x = x.detach().requires_grad_(True)
        tt = torch.full((1,), int(t_cur), device=device, dtype=torch.long)
        eps = model(x, tt)
        x0_hat = (x - (1 - ab_t).sqrt() * eps) / ab_t.sqrt()

        # likelihood guidance through the flux seam (DPS Eq. 16 form:
        # gradient of the residual NORM; the 1/||r|| inside makes zeta
        # behave like the paper's fixed step)
        x0_flux = seam.model_to_flux(x0_hat)
        resid = mask * (y - (alpha * op.C(x0_flux) + sky))
        norm = resid.pow(2).sum().sqrt()
        grad = torch.autograd.grad(norm, x)[0]

        with torch.no_grad():
            # DDIM-form ancestral update (eta=1) on the (possibly respaced)
            # grid; at steps == T this reduces to the standard DDPM step.
            if t_next >= 0:
                sigma = (((1 - ab_n) / (1 - ab_t)).sqrt()
                         * (1 - ab_t / ab_n).sqrt())
                dir_coeff = (1 - ab_n - sigma ** 2).clamp(min=0).sqrt()
                x_prev = (ab_n.sqrt() * x0_hat.detach()
                          + dir_coeff * eps.detach()
                          + sigma * torch.randn_like(x))
            else:
                x_prev = x0_hat.detach()
            x = x_prev - zeta * grad

        if verbose and (i % log_every == 0 or t_next < 0):
            print(f"  step {i+1:4d}/{len(ts)}  t={int(t_cur):4d}  "
                  f"||y - A(x0_hat)|| = {float(norm):.4e}")

    with torch.no_grad():
        return seam.model_to_flux(x.detach())


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(
        description="DPS deconvolution (arXiv:2411.19158 algorithm) with "
                    "the local diffusion priors")
    p.add_argument("--ckpt", default="flat_cnn_stars.pt",
                   help="flat_cnn_diffusion.py or train_sharp_prior.py "
                        "checkpoint (format auto-detected)")
    p.add_argument("--input", required=True, help="blurry FITS patch")
    p.add_argument("--truth", default=None,
                   help="sharp FITS patch for ground-truth comparison")
    p.add_argument("--psf-file", default="psf_measured.fits")
    p.add_argument("--psf-sigma", type=float, default=None,
                   help="Gaussian PSF instead of --psf-file")
    p.add_argument("--alpha", type=float, default=ALPHA_DEFAULT,
                   help="multiplicative flux factor blurry/sharp "
                        f"(default {ALPHA_DEFAULT}, global Theil-Sen slope)")
    p.add_argument("--sky", type=float, default=SKY_DEFAULT,
                   help="additive per-pixel sky pedestal of the blurry frame "
                        f"(default {SKY_DEFAULT}, global Theil-Sen intercept)")
    p.add_argument("--calibrate-from-truth", action="store_true",
                   help="fit (alpha, sky) for THIS pair by least squares of "
                        "y against psf*truth (diagnostic use)")
    p.add_argument("--zeta", type=float, default=0.3,
                   help="DPS guidance step size (raise -> data-faithful, "
                        "lower -> prior-faithful)")
    p.add_argument("--steps", type=int, default=0,
                   help="reverse steps; 0 = full trained chain. Lower for "
                        "quick CPU runs (e.g. 100)")
    p.add_argument("--n-samples", type=int, default=1,
                   help=">1: output = posterior mean, plus a per-pixel "
                        "std FITS (hallucination diagnostic)")
    p.add_argument("--border-margin", type=int, default=12,
                   help="mask this many border px out of the likelihood "
                        "(PSF support runs off the frame there)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default="dps_out")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model, alpha_bar, seam, T, label = load_prior(args.ckpt, device)
    print(f"Prior: {args.ckpt} -> {label}")
    steps = args.steps if args.steps > 0 else T

    y_np = afits.getdata(args.input).astype(np.float32)
    y = torch.from_numpy(y_np)[None, None].to(device)
    H, W = y_np.shape

    if args.psf_sigma is not None:
        op = PSFOperator(gaussian_kernel(args.psf_sigma), device)
    else:
        op = PSFOperator(afits.getdata(args.psf_file).astype(np.float64),
                         device)

    alpha, sky = args.alpha, args.sky
    truth_np = None
    if args.truth:
        truth_np = afits.getdata(args.truth).astype(np.float32)
        if args.calibrate_from_truth:
            with torch.no_grad():
                ct = op.C(torch.from_numpy(truth_np)[None, None]
                          .to(device))[0, 0].cpu().numpy().ravel()
            A_mat = np.stack([ct, np.ones_like(ct)], axis=1)
            sol, *_ = np.linalg.lstsq(A_mat, y_np.ravel(), rcond=None)
            alpha, sky = float(sol[0]), float(sol[1])
            print(f"[calib] this pair: alpha = {alpha:.4f}, "
                  f"sky = {sky:.4g}/px")
    print(f"Forward model: y = {alpha:.3f} * (psf * x) + {sky:.3g}")

    mask = torch.ones(1, 1, H, W, device=device)
    m = args.border_margin
    if m > 0:
        mask[..., :m, :] = 0
        mask[..., -m:, :] = 0
        mask[..., :, :m] = 0
        mask[..., :, -m:] = 0

    print(f"DPS: {steps} steps, zeta = {args.zeta}, "
          f"{args.n_samples} sample(s)")
    samples = []
    for s in range(args.n_samples):
        torch.manual_seed(args.seed + s)
        x_flux = dps_sample(model, alpha_bar, seam, y, op, alpha, sky,
                            args.zeta, steps, device, mask=mask,
                            verbose=(s == 0))
        samples.append(x_flux[0, 0].cpu().numpy())
        if args.n_samples > 1:
            print(f"  sample {s+1}/{args.n_samples} done")
    x_np = (samples[0] if args.n_samples == 1
            else np.mean(samples, axis=0)).astype(np.float32)

    base = os.path.splitext(os.path.basename(args.input))[0]
    fits_out = os.path.join(args.out_dir, f"{base}_dps.fits")
    afits.writeto(fits_out, x_np, overwrite=True)
    if args.n_samples > 1:
        std_out = os.path.join(args.out_dir, f"{base}_dps_std.fits")
        afits.writeto(std_out, np.std(samples, axis=0).astype(np.float32),
                      overwrite=True)
        print(f"Wrote {std_out}")

    # ---- self-consistency + ground-truth photometry report ----
    with torch.no_grad():
        ax = (alpha * op.C(torch.from_numpy(x_np)[None, None].to(device))
              + sky)[0, 0].cpu().numpy()
    inner = np.s_[m:H - m, m:W - m] if m > 0 else np.s_[:, :]
    rel_resid = (np.linalg.norm((y_np - ax)[inner])
                 / max(np.linalg.norm(y_np[inner]), 1e-30))
    noise_rel = (_sigma_clipped_std(y_np) * math.sqrt(y_np[inner].size)
                 / max(np.linalg.norm(y_np[inner]), 1e-30))
    print(f"\n[check] ||y - A(x_hat)|| / ||y|| (interior) = {rel_resid:.4f}"
          f"   (noise-level expectation ~ {noise_rel:.4f})")
    if truth_np is not None:
        r = x_np[inner].sum() / max(truth_np[inner].sum(), 1e-30)
        rmse = float(np.sqrt(np.mean((x_np - truth_np)[inner] ** 2)))
        print(f"[check] flux(x_hat) / flux(truth) (interior) = {r:.4f}  "
              f"(should be ~1; the old PnP pipeline gave ~0.25)")
        print(f"[check] RMSE(x_hat, truth) (interior) = {rmse:.4e} flux")

    # ---- figure ----
    n_panels = 3 if truth_np is not None else 2
    fig, axes = plt.subplots(1, n_panels + 1,
                             figsize=(4 * (n_panels + 1), 4))
    show(axes[0], y_np, "blurry input y")
    show(axes[1], x_np,
         f"DPS reconstruction\n({steps} steps, zeta={args.zeta}"
         + (f", mean of {args.n_samples}" if args.n_samples > 1 else "")
         + ")")
    if truth_np is not None:
        show(axes[2], truth_np, "true sharp")
    resid = y_np - ax
    vmax = max(float(np.percentile(np.abs(resid[inner]), 99.5)), 1e-30)
    axes[-1].imshow(resid, origin="lower", cmap="RdBu_r",
                    vmin=-vmax, vmax=vmax)
    axes[-1].set_title("y - A(x_hat)", fontsize=9)
    axes[-1].axis("off")
    fig.tight_layout()
    png_out = os.path.join(args.out_dir, f"{base}_dps.png")
    fig.savefig(png_out, dpi=150)
    plt.close(fig)
    print(f"Wrote {fits_out}")
    print(f"Wrote {png_out}")


if __name__ == "__main__":
    main()
