#!/usr/bin/env python3
"""Measure the deconvolution kernel from the OBSERVED image alone -- no truth.

Why this exists
---------------
`estimate_true_psf.py` builds psf_50_true.fits by Fourier division of the
blurry global by the SHARP global:

    K = (B * conj(S)) / (|S|^2 + reg)      # S = FFT(sharp) = the ground truth

That is an ORACLE. It cannot be computed on data where the sharp image is what
you are trying to recover, so every metric obtained with it is optimistic by an
unknown amount. This script estimates the same operator using only the observed
image, so the gap between the two is measurable.

Why an ePSF is the right object here (checked, not assumed)
-----------------------------------------------------------
In general blurry = k * sharp makes k the blur RELATIVE TO THE SHARP IMAGE, not
relative to a point source, so a star-stacked ePSF (which measures the blur
relative to a point source) would be the wrong operator whenever the sharp
image is itself resolved. Measured on m31bK50: the sharp global's stars have
peak-normalised radial profile 1.000, 0.000, 0.000, ... -- they are literally
single pixels, because that global is a point-source MODEL rather than an
observation. So PSF_sharp = delta and k = PSF_blurry exactly, and stacking
stars in the observed image is the correct estimator.

The blurry global has FWHM ~4 px with wings to ~6 px, so 31x31 (matching
psf_50_true) is ample support.

The hard part is confusion
--------------------------
Every 64x64 patch of this field holds ~120 sources, so isolated stars are
scarce and every star's wings are contaminated by neighbours. That -- not only
the wrong-source-file mistake -- is likely why the original DAOStarFinder ePSF
reached a 72% residual. This script therefore applies an aggressive isolation
cut and reports how many stars survive it; if that count is small, treat the
wings of the result with suspicion.

Usage
-----
    python estimate_epsf_blind.py --out psf_50_epsf.fits
    python estimate_epsf_blind.py --compare psf_50_true.fits   # MTF vs oracle
"""

import argparse

import numpy as np
from astropy.io import fits
from astropy.nddata import NDData
from astropy.stats import sigma_clipped_stats
from astropy.table import Table
from photutils.detection import DAOStarFinder
from photutils.psf import EPSFBuilder, extract_stars


def load_image(path):
    with fits.open(path) as hdul:
        for hdu in hdul:
            if hdu.data is not None and np.ndim(hdu.data) == 2:
                return hdu.data.astype(np.float64)
    raise ValueError(f"no 2-D image HDU in {path}")


def find_isolated_stars(img, fwhm, nsigma, isolation, sat_frac, edge, verbose=True):
    """Detect sources, then keep only bright, unsaturated, ISOLATED ones."""
    mean, median, std = sigma_clipped_stats(img, sigma=3.0, maxiters=5)
    if verbose:
        print(f"[bkg] median {median:.4g}  std {std:.4g}")
    finder = DAOStarFinder(fwhm=fwhm, threshold=nsigma * std)
    src = finder(img - median)
    if src is None or len(src) == 0:
        raise SystemExit("no sources detected -- lower --nsigma")
    n0 = len(src)

    x = np.asarray(src["xcentroid"]); y = np.asarray(src["ycentroid"])
    peak = np.asarray(src["peak"])

    # saturation: reject the top tail outright, and anything with a flat core
    sat = np.percentile(peak, 100 * (1 - sat_frac))
    keep = peak < sat

    # edges: need the full cutout plus room for centroiding
    keep &= (x > edge) & (x < img.shape[1] - edge)
    keep &= (y > edge) & (y < img.shape[0] - edge)

    # brightness floor: the faint half carries no wing information
    keep &= peak > np.percentile(peak[keep], 50)
    n1 = int(keep.sum())

    # ISOLATION against EVERY detection, not just the surviving ones -- a faint
    # neighbour contaminates the wings just as effectively as a bright one.
    xs, ys = x[keep], y[keep]
    from scipy.spatial import cKDTree
    tree = cKDTree(np.c_[x, y])
    iso = np.array([len(tree.query_ball_point((xi, yi), isolation)) <= 1
                    for xi, yi in zip(xs, ys)])
    if verbose:
        print(f"[stars] detected {n0}  -> after bright/unsat/edge {n1} "
              f"-> after isolation r={isolation}px {int(iso.sum())}")
    return Table({"x": xs[iso], "y": ys[iso]}), median


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image", default="/home/alex/noir_ml/global/ml-decon/"
                                      "data/m31bK50_trim.fits",
                   help="the OBSERVED global -- the only input, by design")
    p.add_argument("--out", default="psf_50_epsf.fits")
    p.add_argument("--size", type=int, default=31, help="cutout/kernel size")
    p.add_argument("--fwhm", type=float, default=4.0)
    p.add_argument("--nsigma", type=float, default=10.0)
    p.add_argument("--isolation", type=float, default=20.0,
                   help="reject a star with ANY other detection within this "
                        "radius (px). The binding cut in a crowded field.")
    p.add_argument("--sat-frac", type=float, default=0.02,
                   help="reject this top fraction of peaks as saturated")
    p.add_argument("--max-stars", type=int, default=500)
    p.add_argument("--maxiters", type=int, default=10)
    p.add_argument("--compare", default=None,
                   help="an existing PSF FITS to compare MTFs against")
    args = p.parse_args()

    img = load_image(args.image)
    print(f"[in]  {args.image}  {img.shape}")

    stars_tbl, median = find_isolated_stars(
        img, args.fwhm, args.nsigma, args.isolation, args.sat_frac,
        edge=args.size)
    if len(stars_tbl) == 0:
        raise SystemExit("no isolated stars survived -- relax --isolation")
    if len(stars_tbl) > args.max_stars:
        stars_tbl = stars_tbl[:args.max_stars]

    stars = extract_stars(NDData(data=img - median), stars_tbl, size=args.size)
    print(f"[epsf] stacking {len(stars)} cutouts of {args.size}x{args.size}")

    # oversampling=1: we need a kernel at NATIVE sampling that drops straight
    # into make_otf, not an oversampled model.
    builder = EPSFBuilder(oversampling=1, maxiters=args.maxiters,
                          progress_bar=False)
    epsf, fitted = builder(stars)

    k = np.asarray(epsf.data, dtype=np.float64)
    k = np.clip(k, 0, None)          # same convention as estimate_true_psf.py
    k /= k.sum()
    fits.PrimaryHDU(k).writeto(args.out, overwrite=True)
    print(f"[out] wrote {args.out}  shape {k.shape}  sum {k.sum():.4f}")

    c = k.shape[0] // 2
    row = k[c] / k[c, c]
    print("[prof] peak-normalised row: " +
          " ".join(f"{v:.3f}" for v in row[c:c + 6]))

    if args.compare:
        ref = np.asarray(fits.getdata(args.compare), dtype=np.float64).squeeze()
        ref = ref / ref.sum()
        print(f"\n[cmp] {args.out} vs {args.compare} -- radial MTF on a 64x64 grid")
        import torch
        from red_pnp_deconvolve import make_otf
        Ka = make_otf(k, (64, 64), "cpu").numpy()
        Kb = make_otf(ref, (64, 64), "cpu").numpy()
        fy = np.fft.fftfreq(64)[:, None]; fx = np.fft.rfftfreq(64)[None, :]
        rad = np.sqrt(fy ** 2 + fx ** 2)
        print(f"{'freq':>11}{'ePSF':>9}{'oracle':>9}{'ratio':>8}")
        for lo, hi in [(0, .05), (.05, .1), (.1, .15), (.15, .2), (.2, .25),
                       (.25, .3), (.3, .4), (.4, .5)]:
            m = (rad >= lo) & (rad < hi)
            if m.sum() < 3:
                continue
            a = np.abs(Ka[m]).mean(); b = np.abs(Kb[m]).mean()
            print(f"{lo:.2f}-{hi:<5.2f}{a:9.4f}{b:9.4f}{a / max(b, 1e-12):8.2f}")


if __name__ == "__main__":
    main()
