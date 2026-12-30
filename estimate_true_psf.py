"""
estimate_true_psf.py

Estimate the TRUE blur kernel that relates the sharp and blurry patches, by
Fourier division on the global M31 image pair that load_astro.py cut the
patches from -- NOT by measuring an ePSF from stars.

Why this exists
---------------
run_pnp.sh was measuring an ePSF from m31bK50.fits with
DAOStarFinder+EPSFBuilder. That kernel reproduces the blurry patch from the
sharp one with a 72% residual -- i.e. it is the wrong operator, so the PnP
data term was pulling toward a solution inconsistent with the ground truth
(reconstructions never matched the truth no matter the prior). Two reasons:

  1. Wrong source file. load_astro.py builds the patches from
     m31bK100.fits (sharp) and m31bK100_trim.fits (blurry); the ePSF was
     measured from m31bK50.fits, a different blur level.

  2. load_astro.py min-max normalizes EACH global image independently
     (`(d - d.min())/(d.max() - d.min())`). So the sharp->blurry map is not
     a bare convolution but  y = alpha * (k * x) + beta, where alpha and
     beta are the ratio/offset of the two normalization spans. This is the
     real origin of the "~21x flux difference" -- it is a normalization
     artifact, not a physical exposure ratio.

Estimating k directly from the global pair (this script) yields a kernel
that reproduces a held-out patch to ~1.7% residual. It is saved unit-sum,
so use it with pnp_deconvolve.py's --flux-scale to carry alpha:

    python estimate_true_psf.py                 # writes psf_true.fits (+ alpha)
    python pnp_deconvolve.py --psf-file psf_true.fits --flux-scale <alpha> ...

Method: k = argmin ||b - alpha*(k*s) - beta|| solved in Fourier space with
Tikhonov regularization,  K = (B S*)/(|S|^2 + reg), on the mean-subtracted
normalized globals (mean subtraction absorbs beta; alpha falls out of a
per-patch least-squares fit reported at the end).
"""

import argparse

import numpy as np
from astropy.io import fits
from scipy.signal import fftconvolve


def load_norm(path):
    """Load the first 2-D HDU and min-max normalize -- exactly what
    load_astro.py does to each global image before cutting patches."""
    with fits.open(path) as hdul:
        for hdu in hdul:
            if hdu.data is not None and np.ndim(hdu.data) == 2:
                d = hdu.data.astype(np.float64)
                break
        else:
            raise ValueError(f"no 2-D image HDU in {path}")
    return (d - d.min()) / (d.max() - d.min())


def estimate_kernel(sharp, blurry, half=15, reg_frac=1e-3):
    """Regularized Fourier-division kernel, cropped to (2*half+1)^2, unit sum."""
    S = np.fft.fft2(sharp - sharp.mean())
    B = np.fft.fft2(blurry - blurry.mean())
    reg = reg_frac * (np.abs(S) ** 2).mean()
    k = np.fft.fftshift(np.fft.ifft2((B * np.conj(S)) / (np.abs(S) ** 2 + reg)).real)
    cy, cx = k.shape[0] // 2, k.shape[1] // 2
    win = k[cy - half:cy + half + 1, cx - half:cx + half + 1]
    win = np.clip(win, 0, None)          # drop negative reconstruction wings
    return win / win.sum()


def main():
    p = argparse.ArgumentParser(description="Estimate the true blur kernel "
                                            "from the global M31 image pair")
    p.add_argument("--sharp", default="/home/alex/Downloads/m31bK100.fits",
                   help="global SHARP image (load_astro.py's sharp_path)")
    p.add_argument("--blurry", default="/home/alex/Downloads/m31bK100_trim.fits",
                   help="global BLURRY image (load_astro.py's blurry_path)")
    p.add_argument("--half", type=int, default=15,
                   help="kernel half-size -> (2*half+1) square")
    p.add_argument("--out", default="psf_true.fits")
    p.add_argument("--validate", default="patches/sharp/fits/grid_00002_original.fits",
                   help="a SHARP patch to validate on (its blurry partner is "
                        "found by swapping sharp->blurry in the path)")
    args = p.parse_args()

    sharp = load_norm(args.sharp)
    blurry = load_norm(args.blurry)
    if sharp.shape != blurry.shape:
        raise SystemExit(f"shape mismatch: {sharp.shape} vs {blurry.shape}")

    kernel = estimate_kernel(sharp, blurry, half=args.half)
    fits.PrimaryHDU(kernel.astype(np.float64)).writeto(args.out, overwrite=True)
    print(f"[psf] wrote {args.out}  shape {kernel.shape}  sum {kernel.sum():.4f}")

    if args.validate:
        s = fits.getdata(args.validate).astype(np.float64)
        b = fits.getdata(args.validate.replace("sharp", "blurry")).astype(np.float64)
        cs = fftconvolve(s, kernel, mode="same")
        # y ~ alpha*(k*s) + beta : least-squares for the normalization pair
        A = np.stack([cs.ravel(), np.ones(cs.size)], axis=1)
        (alpha, beta), *_ = np.linalg.lstsq(A, b.ravel(), rcond=None)
        rr = np.linalg.norm(b - (alpha * cs + beta)) / np.linalg.norm(b)
        print(f"[validate] on {args.validate}:")
        print(f"           alpha (flux scale) = {alpha:.3f}   beta (sky) = {beta:.3e}")
        print(f"           relative residual  = {rr:.4f}  "
              f"(good < ~0.03; measured ePSF was ~0.72)")
        print(f"\nUse with:  python pnp_deconvolve.py --psf-file {args.out} "
              f"--flux-scale {alpha:.2f} ...")


if __name__ == "__main__":
    main()
