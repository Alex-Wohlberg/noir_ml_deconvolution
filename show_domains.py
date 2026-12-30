"""
show_domains.py

Render the SAME patch under different display domains / stretches, side by
side, so you can see how much of what you "see" is the data versus the
rendering choice.

Panels:
  1. linear, full range          -- what raw min-max display shows (usually
                                    a few hot pixels on black)
  2. linear, 1-99.5 percentile   -- linear with outlier-resistant limits
  3. sqrt stretch                -- mild compression (Poisson-VST flavored)
  4. log10(x + eps)              -- classic log display, eps = noise sigma
  5. asinh, b = 1 sigma          -- the training-transform regime
  6. asinh, b = 10 sigma         -- gentler asinh (noise suppressed)

All panels show identical pixels; only the mapping to grayscale changes.
The printed noise sigma is estimated from the patch itself (sigma-clipped).

Usage:
  python show_domains.py patches/sharp/fits/grid_00002_original.fits
  python show_domains.py sharp.fits --compare blurry.fits   # two rows
"""

import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def sigma_clipped_std(a, iters=5, k=3.0):
    a = np.asarray(a, dtype=np.float64).ravel().copy()
    for _ in range(iters):
        med, std = np.median(a), np.std(a)
        keep = np.abs(a - med) < k * std
        if keep.sum() == 0:
            return float(std)
        a = a[keep]
    return float(np.std(a))


def stretches(img: np.ndarray, sigma: float):
    """Return list of (title, rendered_array). Rendering maps to [0,1]."""
    p1, p995 = np.percentile(img, [1, 99.5])
    span = max(p995 - p1, 1e-30)
    pos = np.clip(img, 0, None)

    def norm01(a):
        lo, hi = a.min(), a.max()
        return (a - lo) / max(hi - lo, 1e-30)

    out = []
    out.append(("linear, full range\n(outliers own the scale)",
                norm01(img)))
    out.append((f"linear, 1-99.5 pct\n[{p1:.2e}, {p995:.2e}]",
                np.clip((img - p1) / span, 0, 1)))
    out.append(("sqrt stretch\n(mild, Poisson-VST flavored)",
                norm01(np.sqrt(np.clip((img - p1) / span, 0, 1)))))
    eps = max(sigma, 1e-30)
    out.append((f"log10(x + eps), eps = 1 sigma\n(undefined without the eps)",
                norm01(np.log10(pos + eps))))
    out.append((f"asinh, b = 1 sigma = {sigma:.2e}\n(training-transform regime)",
                norm01(np.arcsinh(img / eps))))
    out.append((f"asinh, b = 10 sigma\n(noise pushed toward linear/black)",
                norm01(np.arcsinh(img / (10 * eps)))))
    return out


def main():
    p = argparse.ArgumentParser(description="One patch, many display domains")
    p.add_argument("input", help="FITS patch")
    p.add_argument("--compare", default=None,
                   help="optional second FITS patch (e.g. the blurry partner)"
                        " rendered as a second row with the same stretches")
    p.add_argument("--out", default=None, help="output PNG path")
    args = p.parse_args()

    from astropy.io import fits as afits
    imgs = [(os.path.basename(args.input),
             afits.getdata(args.input).astype(np.float64))]
    if args.compare:
        imgs.append((os.path.basename(args.compare),
                     afits.getdata(args.compare).astype(np.float64)))

    rows = len(imgs)
    fig, axes = plt.subplots(rows, 6, figsize=(19, 3.4 * rows), squeeze=False)
    for r, (name, img) in enumerate(imgs):
        sigma = sigma_clipped_std(img)
        print(f"{name}: sigma-clipped noise sigma = {sigma:.3e}, "
              f"min = {img.min():.3e}, max = {img.max():.3e}, "
              f"99.9th pct = {np.percentile(img, 99.9):.3e}")
        for c, (title, rendered) in enumerate(stretches(img, sigma)):
            ax = axes[r][c]
            ax.imshow(rendered, origin="lower", cmap="gray", vmin=0, vmax=1)
            ax.set_title(title, fontsize=7)
            ax.axis("off")
            if c == 0:
                ax.text(-0.08, 0.5, name, transform=ax.transAxes,
                        rotation=90, va="center", ha="right", fontsize=8)

    fig.suptitle("Same pixels, different display domains -- everything that "
                 "changes between panels is rendering, not data")
    fig.tight_layout()
    out = args.out or (os.path.splitext(os.path.basename(args.input))[0]
                       + "_domains.png")
    fig.savefig(out, dpi=150)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()