#!/usr/bin/env python3
"""Give a sparse ideal the same noise floor the reference ideal has.

Why
---
m31bK50.fits (the ideal the checkpoint was trained against) is NOT a clean
point-source model: its sources sit on a WHITE noise floor -- background mean
0.0127, std 0.0174, 7.75% exact zeros, autocorrelation 0.066 at lag 1. So the
prior includes "reproduce a noise floor", which is why the trained model fills
an empty sky and why solver_metrics carries the `floor_frac 7.03% -- MATCH
this` note.

m3201newK.fits is sources on genuine zero (91% zeros). The m31 prior therefore
sees it as far out of distribution and invents a background, giving flux/truth
of 10-15.

This adds a matched floor so the two ideals are structurally comparable.

Method: rather than assume a distribution shape, SAMPLE the reference's own
background pixels (sources masked out) and rescale them by the ratio of the two
images' source-flux anchors (p99.9). That reproduces the reference's
distribution INCLUDING its zero fraction, which a floored Gaussian does not --
a Gaussian with m31's post-floor mean/std would give 23% zeros, not 7.75%.

HONEST CAVEAT: this fabricates a noise floor in the TARGET. The model will then
be scored on reproducing noise that carries no information. It makes the m31
checkpoint applicable to m32; it does not make m32 more correct, and any method
compared against the modified truth must use the same modified truth.
"""

import argparse

import numpy as np
from astropy.io import fits
from scipy.ndimage import maximum_filter


def background_pixels(img, box=5):
    """Pixel values with local maxima and their neighbourhoods removed."""
    src = maximum_filter(img, size=box) == img
    src = maximum_filter(src & (img > 0), size=box)
    return img[~src], float(src.mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", default="/home/alex/noir_ml/global/ml-decon/"
                                           "data/m31bK50.fits",
                    help="the ideal whose noise floor is being copied")
    ap.add_argument("--target", default="/home/alex/noir_ml/global/ml-decon/"
                                        "data/m32/m3201newK.fits",
                    help="the sparse ideal to give a floor to")
    ap.add_argument("--out", required=True)
    ap.add_argument("--anchor-pct", type=float, default=99.9,
                    help="source-flux percentile used to put the two images on "
                         "a common scale")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="extra multiplier on the injected floor")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ref-sample", type=int, default=4_000_000,
                    help="how many reference background pixels to draw from")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    ref = np.asarray(fits.getdata(args.reference), dtype=np.float64)
    tgt = np.asarray(fits.getdata(args.target), dtype=np.float64)

    ref_bg, ref_srcfrac = background_pixels(ref)
    if ref_bg.size > args.ref_sample:
        ref_bg = rng.choice(ref_bg, args.ref_sample, replace=False)

    a_ref = float(np.percentile(ref, args.anchor_pct))
    a_tgt = float(np.percentile(tgt, args.anchor_pct))
    ratio = (a_tgt / a_ref) * args.scale

    print(f"[ref] {args.reference}")
    print(f"      background: mean {ref_bg.mean():.6g}  std {ref_bg.std():.6g}  "
          f"zeros {100 * (ref_bg == 0).mean():.2f}%   (source px {100*ref_srcfrac:.1f}%)")
    print(f"[anchor] p{args.anchor_pct}: ref {a_ref:.6g}  target {a_tgt:.6g}  "
          f"-> scale {ratio:.6g}")

    floor = rng.choice(ref_bg, tgt.size, replace=True).reshape(tgt.shape) * ratio
    out = np.clip(tgt + floor, 0.0, None)

    print(f"[out] occupancy {100 * (tgt > 0).mean():.2f}% -> "
          f"{100 * (out > 0).mean():.2f}%   "
          f"(reference {100 * (ref > 0).mean():.2f}%)")
    print(f"      total flux x{out.sum() / max(tgt.sum(), 1e-30):.4f}  "
          f"median {np.median(out):.6g} (reference {np.median(ref):.6g})")

    hdr = fits.getheader(args.target)
    hdr["HISTORY"] = f"noise floor copied from {args.reference} x{ratio:.4g}"
    fits.PrimaryHDU(out.astype(np.float32), header=hdr).writeto(
        args.out, overwrite=True)
    print(f"[out] wrote {args.out}")


if __name__ == "__main__":
    main()
