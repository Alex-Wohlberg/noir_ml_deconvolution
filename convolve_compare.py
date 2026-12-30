"""
convolve_compare.py

Convolve an input FITS patch with a specified blur kernel and compare the
result against a reference blurry patch. The most useful instance: push a
RECONSTRUCTION back through the forward model and compare to the actual
observation -- "if my deconvolution were the truth, would the telescope have
seen what it actually saw?" This is the reconstruction-side twin of the
forward check in poisson_pnp_deconvolve.py (which does the same for the
true sharp patch).

Panels: input x | C(x) = PSF * x | reference y | residual y - C(x)
Stats:  flux(y)/flux(Cx), relative residual, registration shift.

Interpretation guide:
  - flux ratio ~ 21 with rel. residual ~ 20: the known global flux factor,
    not a structural mismatch (see flux_difference.py).
  - residual structure at bright-star positions: PSF shape mismatch or
    reconstruction flux errors.
  - rim of residual at patch edges: border flux leakage (expected).

Usage:
  python convolve_compare.py patches/sharp/fits/grid_00002_original.fits  \
      --reference patches/blurry/fits/grid_00002_original.fits \
      --psf-sigma 2.0 --out-dir convcheck
"""

import argparse
import os

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pnp_deconvolve import PSFOperator, gaussian_kernel, show, get_device


def main():
    p = argparse.ArgumentParser(description="Convolve a FITS with a kernel "
                                            "and compare to a blurry reference")
    p.add_argument("input", help="FITS to convolve (e.g. a reconstruction, "
                                 "or the sharp truth)")
    p.add_argument("--reference", required=True,
                   help="blurry ground-truth FITS to compare against")
    p.add_argument("--psf-file", default=None, help="FITS kernel (odd-sized)")
    p.add_argument("--psf-sigma", type=float, default=None,
                   help="Gaussian PSF sigma in px (if no --psf-file)")
    p.add_argument("--display", choices=["linear", "deep", "gentle"],
                   default="linear", help="stretch for the image panels")
    p.add_argument("--out-dir", default="convcheck")
    args = p.parse_args()

    if (args.psf_file is None) == (args.psf_sigma is None):
        p.error("provide exactly one of --psf-file / --psf-sigma")
    os.makedirs(args.out_dir, exist_ok=True)
    device = get_device()

    from astropy.io import fits as afits
    x_np = afits.getdata(args.input).astype(np.float32)
    y_np = afits.getdata(args.reference).astype(np.float32)
    if x_np.shape != y_np.shape:
        raise ValueError(f"shape mismatch: input {x_np.shape} vs "
                         f"reference {y_np.shape}")

    if args.psf_file:
        kernel = afits.getdata(args.psf_file).astype(np.float64)
    else:
        kernel = gaussian_kernel(args.psf_sigma)
    op = PSFOperator(kernel, device)

    x = torch.from_numpy(x_np)[None, None].to(device)
    cx = op.C(x)[0, 0].cpu().numpy()

    flux_ratio = float(y_np.sum() / max(cx.sum(), 1e-30))
    resid = y_np - cx
    rel_resid = float(np.linalg.norm(resid) / max(np.linalg.norm(cx), 1e-30))

    F1 = np.fft.fft2(y_np - y_np.mean())
    F2 = np.fft.fft2(cx - cx.mean())
    xc = np.fft.fftshift(np.fft.ifft2(F1 * np.conj(F2)).real)
    py, px = np.unravel_index(np.argmax(xc), xc.shape)
    shift = (int(py - y_np.shape[0] // 2), int(px - y_np.shape[1] // 2))

    b = None if args.display == "linear" else args.display
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    show(axes[0], x_np, f"input x\n{os.path.basename(args.input)}", b=b)
    show(axes[1], cx, "C(x) = PSF * input", b=b)
    show(axes[2], y_np,
         f"reference blurry y\n{os.path.basename(args.reference)}", b=b)
    vmax = np.percentile(np.abs(resid), 99.5)
    axes[3].imshow(resid, origin="lower", cmap="RdBu_r",
                   vmin=-max(vmax, 1e-30), vmax=max(vmax, 1e-30))
    axes[3].set_title("residual  y - C(x)", fontsize=9)
    axes[3].axis("off")
    fig.suptitle(f"flux(y)/flux(Cx) = {flux_ratio:.3f}   "
                 f"rel. residual = {rel_resid:.3f}   shift = {shift}")
    fig.tight_layout()

    base = os.path.splitext(os.path.basename(args.input))[0]
    png = os.path.join(args.out_dir, f"{base}_convcheck.png")
    fig.savefig(png, dpi=150)
    plt.close(fig)
    afits.writeto(os.path.join(args.out_dir, f"{base}_conv.fits"),
                  cx.astype(np.float32), overwrite=True)

    print(f"flux(y) / flux(C @ input)  = {flux_ratio:.4f}")
    print(f"relative residual          = {rel_resid:.4f}")
    print(f"registration shift (dy,dx) = {shift}")
    print(f"Wrote {png}")
    print(f"Wrote {os.path.join(args.out_dir, f'{base}_conv.fits')}")


if __name__ == "__main__":
    main()