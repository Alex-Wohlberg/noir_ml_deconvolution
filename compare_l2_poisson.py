"""
compare_l2_poisson.py

Head-to-head comparison of the two data-fidelity choices on the SAME patch,
SAME trained diffusion prior, SAME PSF:

  A. L2 PnP-PGD        (pnp_deconvolve.pnp_pgd)      -- Gaussian likelihood,
                                                        negatives preserved
  B. Poisson P4IP ADMM (poisson_pnp_deconvolve.p4ip) -- Poisson likelihood,
                                                        y clipped at zero

Produces a side-by-side PNG and, if --truth is given, quantitative metrics:
relative L2 error, total-flux ratio, and the faint-end bias (mean residual
over pixels where truth < k*noise_sigma) -- the statistic where the clip's
asymmetry is predicted to show up.

Usage:
  python compare_l2_poisson.py \
      --ckpt flat_cnn_stars.pt --transform-json flat_cnn_stars_transform.json \
      --input patches/blurry/fits/grid_00002.fits \
      --truth patches/sharp/fits/grid_00002.fits \
      --psf-sigma 2.2 --out-dir compare_out
"""

import argparse
import os

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from flat_cnn_diffusion import AsinhProx
from pnp_deconvolve import (PSFOperator, gaussian_kernel, load_model, show,
                            pnp_pgd)
from poisson_pnp_deconvolve import p4ip


def metrics(x, truth, noise_sigma, k_faint=5.0):
    resid = x - truth
    rel_l2 = float(np.linalg.norm(resid) / np.linalg.norm(truth))
    flux_ratio = float(x.sum() / truth.sum())
    faint = truth < k_faint * noise_sigma
    faint_bias = float(resid[faint].mean()) if faint.any() else float("nan")
    return {"rel_l2": rel_l2, "flux_ratio": flux_ratio,
            "faint_bias": faint_bias}


def main():
    p = argparse.ArgumentParser(description="Compare L2 vs Poisson data terms")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--transform-json", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--truth", default=None)
    p.add_argument("--psf-file", default=None)
    p.add_argument("--psf-sigma", type=float, default=None)
    # L2 knobs
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--border-margin", type=int, default=0)
    # Poisson knobs
    p.add_argument("--peak", type=float, default=1000.0)
    p.add_argument("--outer", type=int, default=20)
    p.add_argument("--inner", type=int, default=60)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--lam-step", type=float, default=1.3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default="compare_out")
    args = p.parse_args()

    if (args.psf_file is None) == (args.psf_sigma is None):
        p.error("provide exactly one of --psf-file / --psf-sigma")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    from flat_cnn_diffusion import get_device
    device = get_device()

    model, schedule, transform, cfg = load_model(
        args.ckpt, args.transform_json, device)
    prox = AsinhProx(model, schedule, transform)

    from astropy.io import fits as afits
    y_flux = afits.getdata(args.input).astype(np.float32)
    y = torch.from_numpy(y_flux)[None, None].to(device)

    if args.psf_file:
        kernel = afits.getdata(args.psf_file).astype(np.float64)
    else:
        kernel = gaussian_kernel(args.psf_sigma)
    op = PSFOperator(kernel, device)

    # ---------------- A: L2 PnP-PGD (negatives preserved) ----------------
    print("=== A: L2 PnP-PGD ===")
    xA, histA = pnp_pgd(y, op, prox, transform, n_iters=args.iters,
                        border_margin=args.border_margin)
    xA_np = xA[0, 0].cpu().numpy()

    # ---------------- B: Poisson P4IP (y clipped at zero) ----------------
    print("=== B: Poisson P4IP ===")
    n_neg = int((y_flux < 0).sum())
    y_clip = np.clip(y_flux, 0.0, None)
    counts_scale = args.peak / max(float(y_clip.max()), 1e-30)
    print(f"[clip] {n_neg} negative pixels ({100*n_neg/y_flux.size:.1f}%) "
          f"set to zero; counts scale {counts_scale:.4g}")
    y_counts = torch.from_numpy(y_clip * counts_scale)[None, None].to(device)
    xB_counts, histB = p4ip(y_counts, op, prox, counts_scale,
                            n_outer=args.outer, n_inner=args.inner,
                            beta=args.beta, lam_step=args.lam_step)
    xB_np = (xB_counts[0, 0].cpu().numpy() / counts_scale).astype(np.float32)

    # ---------------- outputs -------------------------------------------
    base = os.path.splitext(os.path.basename(args.input))[0]
    afits.writeto(os.path.join(args.out_dir, f"{base}_l2.fits"),
                  xA_np, overwrite=True)
    afits.writeto(os.path.join(args.out_dir, f"{base}_p4ip.fits"),
                  xB_np, overwrite=True)

    truth_np = (afits.getdata(args.truth).astype(np.float32)
                if args.truth else None)
    n_panels = 4 if truth_np is not None else 3
    fig, axes = plt.subplots(1, n_panels, figsize=(4 * n_panels, 4))
    show(axes[0], y_flux, "blurry input y")
    show(axes[1], xA_np, f"A: L2 PnP-PGD ({args.iters} it)")
    show(axes[2], xB_np, f"B: Poisson P4IP ({args.outer} it, clip y>=0)")
    if truth_np is not None:
        show(axes[3], truth_np, "true sharp")
    fig.tight_layout()
    png = os.path.join(args.out_dir, f"{base}_compare.png")
    fig.savefig(png, dpi=150)
    plt.close(fig)
    print(f"\nWrote {png}")

    if truth_np is not None:
        ns = transform.noise_sigma
        mA = metrics(xA_np, truth_np, ns)
        mB = metrics(xB_np, truth_np, ns)
        print("\n              metric |        A: L2 |   B: Poisson")
        print(f"        relative L2  | {mA['rel_l2']:12.4f} | {mB['rel_l2']:12.4f}")
        print(f"   total flux ratio  | {mA['flux_ratio']:12.4f} | {mB['flux_ratio']:12.4f}")
        print(f" faint-end bias (<5s)| {mA['faint_bias']:12.4e} | {mB['faint_bias']:12.4e}")
        print("\n(faint-end bias > 0 for B is the predicted signature of "
              "clipping the negative noise tail)")


if __name__ == "__main__":
    main()