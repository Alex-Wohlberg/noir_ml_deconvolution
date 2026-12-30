"""Per-star recovered flux vs true flux -- one panel per method, log-log,
with the 1:1 line and the median ratio.

This is the plot that aggregate flux ratios hide. A solver can sit at a
whole-patch flux ratio of 1.00 while individual stars scatter in opposite
directions, so the per-star scatter around the 1:1 line is the photometry
number that matters, and its spread at the faint end is where the method
actually breaks down.

Both fluxes are measured the same way: circular aperture with a local annulus
background, FORCED at the TRUE position in both images, so centroid
disagreement cannot leak into the flux. Only sources DETECTED in the
reconstruction are plotted -- an undetected source has no photometry, and its
absence is what the completeness curve reports instead.

Detection uses the common truth-derived flux cut by default (see
completeness_analysis.detect): without it a sparse/L1 solver is scored at half
everyone else's threshold.

Usage:
  python flux_scatter.py \
      --recon "fits_all/FISTA_L1/*.fits"      --label "FISTA-L1" \
      --recon "fits_all/ADMM_newtuned/*.fits" --label "ADMM-diffusion" \
      --truth-dir fits_all/truth --out-dir fits_all/flux
"""
import argparse
import glob
import os
import re
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from astropy.io import fits
from astropy.stats import sigma_clipped_stats

sys.path.insert(0, "/home/alex/noir_ml/global/ml-decon/evaluation")
import completeness_analysis as CA

SUFFIX = re.compile(r"_(cond|graikos|pnp|sgpnp|diffpnp|deconv|reweighted"
                    r"|l1only|spaced|linear|strength|recon)\.fits$")


def collect(pattern, truth_dir, args):
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"no files matched {pattern}")
    f_in, f_rec = [], []
    npatch = 0
    for rp in files:
        tp = os.path.join(truth_dir, SUFFIX.sub(".fits", os.path.basename(rp)))
        if not os.path.exists(tp):
            continue
        truth = fits.getdata(tp).astype(np.float64)
        recon = fits.getdata(rp).astype(np.float64)
        if truth.shape != recon.shape:
            continue
        t_xy = CA.detect(truth, args.truth_nsigma, args.box, args.edge)
        if len(t_xy) == 0:
            continue
        common = None
        if not args.per_method_threshold:
            _, tmed, tstd = sigma_clipped_stats(truth, sigma=3.0)
            common = tmed + args.nsigma * tstd
        r_xy = CA.detect(recon, args.nsigma, args.box, args.edge, thresh=common)
        m = CA.match(t_xy, r_xy, args.match_radius)
        if not m:
            continue
        idx = np.array(sorted(m))
        fi = CA.aper_flux(truth, t_xy[idx], args.aper, args.ann_in, args.ann_out)
        fr = CA.aper_flux(recon, t_xy[idx], args.aper, args.ann_in, args.ann_out)
        ok = np.isfinite(fi) & np.isfinite(fr) & (fi > 0) & (fr > 0)
        f_in.extend(fi[ok].tolist()); f_rec.extend(fr[ok].tolist())
        npatch += 1
    return np.asarray(f_in), np.asarray(f_rec), npatch


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--recon", action="append", required=True)
    p.add_argument("--label", action="append", default=None)
    p.add_argument("--truth-dir", default="fits_all/truth")
    p.add_argument("--nsigma", type=float, default=5.0)
    p.add_argument("--truth-nsigma", type=float, default=2.0)
    p.add_argument("--per-method-threshold", action="store_true",
                   help="use each image's own med+nsigma*std instead of the "
                        "common truth-derived cut (not comparable across "
                        "methods; see completeness_analysis.detect)")
    p.add_argument("--box", type=int, default=5)
    p.add_argument("--edge", type=int, default=4)
    p.add_argument("--match-radius", type=float, default=2.5)
    p.add_argument("--aper", type=float, default=3.0)
    p.add_argument("--ann-in", type=float, default=5.0)
    p.add_argument("--ann-out", type=float, default=8.0)
    p.add_argument("--ncol", type=int, default=0, help="0 = auto")
    p.add_argument("--out-dir", default="fits_all/flux")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    labels = args.label or [f"run {i+1}" for i in range(len(args.recon))]
    if len(labels) != len(args.recon):
        raise SystemExit("give one --label per --recon")

    n = len(args.recon)
    ncol = args.ncol or min(n, 3)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 4.4 * nrow),
                             squeeze=False)

    data = []
    for pat, lab in zip(args.recon, labels):
        fi, fr, npatch = collect(pat, args.truth_dir, args)
        data.append((lab, fi, fr, npatch))
    lo = min(d[1].min() for d in data if len(d[1]))
    hi = max(d[1].max() for d in data if len(d[1]))

    for k, (lab, fi, fr, npatch) in enumerate(data):
        ax = axes[k // ncol][k % ncol]
        ratio = fr / fi
        med = float(np.median(ratio))
        # 16-84 percentile half-width: the spread a reader should quote, since
        # the distribution is skewed by blends and a plain std is meaningless.
        sct = float(0.5 * (np.percentile(ratio, 84) - np.percentile(ratio, 16)))
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.2, label="1:1", zorder=3)
        ax.plot(fi, fr, "o", ms=4, alpha=0.55, mew=0)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(lo * 0.7, hi * 1.4); ax.set_ylim(lo * 0.7, hi * 1.4)
        ax.set_title(f"{lab}\nflux: median ratio {med:.2f}   "
                     f"scatter {sct:.2f}   n={len(fi)} ({npatch} patch"
                     f"{'es' if npatch != 1 else ''})", fontsize=9)
        ax.set_xlabel("truth aperture flux")
        ax.set_ylabel("reconstruction aperture flux")
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(alpha=0.3, which="both")
        print(f"{lab:<34} median ratio {med:.3f}  scatter {sct:.3f}  "
              f"n={len(fi)}  patches={npatch}")

    for k in range(n, nrow * ncol):
        axes[k // ncol][k % ncol].axis("off")
    fig.tight_layout()
    png = os.path.join(args.out_dir, "flux_scatter.png")
    fig.savefig(png, dpi=140); plt.close(fig)
    print(f"\nWrote {png}")


if __name__ == "__main__":
    main()
