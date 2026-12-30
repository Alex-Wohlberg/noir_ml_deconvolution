#!/usr/bin/env python3
"""Re-plot a finished reconstruction from its saved .npy/.fits -- no re-solving.

A 512x512 ADMM run costs ~3.4 h, so regenerating a figure by re-running the
solver is never the right move. Everything needed is already on disk:
<out-dir>/val_recon.npy (float64) or <out-dir>/fits/recon/patch_*.fits.

Two stretches, because they answer different questions:

  asinh   the pipeline's own domain. Compresses the bright end by construction,
          so faint structure and background texture are visible but a bright-end
          amplitude error is HIDDEN.
  linear  clipped to a percentile (full range is useless -- one star carries
          most of the peak and everything else goes black). Flux differences at
          the bright end show up directly here.

All panels in a row share one normalization derived from the reference panel,
so differences you see are real. A per-panel stretch previously made a
reconstruction whose bright-star radial profile matched truth to 3e-4 look
visibly blurrier than the truth.

Usage
-----
  # simplest: just the reconstruction, both stretches
  python plot_recon.py --recon m32_vs_l160/val_recon.npy --scale both

  # side by side with the observed and a rival, cropped to the same region
  python plot_recon.py \
      --recon m32_vs_l160/val_recon.npy \
      --observed /home/alex/noir_ml/global/ml-decon/data/m32/m32b_phase_v2ef.fits \
      --compare  /home/alex/noir_ml/global/ml-decon/data/m32/m32b_phase_v2l160.fits \
      --compare-label l160 --region 768:1280,768:1280 \
      --scale both --out m32_vs_l160/replot
"""

import argparse
import os

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

from red_pnp_deconvolve import show, shared_norm


def load_any(path, hdu=0, region=None):
    """Load .npy or .fits -> (N, H, W). Accepts (H,W), (N,H,W), (N,1,H,W)."""
    if path.endswith(".npy"):
        d = np.load(path)
    else:
        from astropy.io import fits
        with fits.open(path) as hl:
            d = hl[hdu].data
    d = np.asarray(d, dtype=np.float64)
    if d.ndim == 4:
        d = d[:, 0]
    elif d.ndim == 2:
        d = d[None]
    elif d.ndim != 3:
        raise SystemExit(f"{path}: cannot interpret shape {d.shape}")
    if region is not None:
        y0, y1, x0, x1 = region
        d = d[:, y0:y1, x0:x1]
    return d


def parse_region(spec):
    if not spec:
        return None
    try:
        ys, xs = spec.split(",")
        return (int(ys.split(":")[0]), int(ys.split(":")[1]),
                int(xs.split(":")[0]), int(xs.split(":")[1]))
    except Exception:
        raise SystemExit("--region must look like Y0:Y1,X0:X1")


def fit_gain(a, b):
    """Least-squares scalar putting `a` on `b`'s scale (for display only)."""
    num = float((a * b).sum())
    den = float((a * a).sum())
    return num / max(den, 1e-30)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--recon", required=True,
                   help="<out-dir>/val_recon.npy, or any .npy/.fits image")
    p.add_argument("--observed", default=None,
                   help="the input frame, shown as the first panel")
    p.add_argument("--compare", default=None,
                   help="a rival reconstruction (gain-matched for display)")
    p.add_argument("--compare-label", default=None)
    p.add_argument("--truth", default=None,
                   help="a real truth, if one exists; also becomes the "
                        "reference the shared stretch is built from")
    p.add_argument("--region", default=None, metavar="Y0:Y1,X0:X1",
                   help="crop --observed/--compare/--truth to match a --recon "
                        "that was solved on a region")
    p.add_argument("--hdu", type=int, default=0)
    p.add_argument("--scale",
                   choices=["asinh", "linear", "both", "combined"],
                   default="both",
                   help="'both' writes two files; 'combined' writes ONE figure "
                        "with an asinh row and a linear row per patch")
    p.add_argument("--linear-pct", type=float, default=99.5, metavar="P",
                   help="upper percentile clip for the linear stretch "
                        "(lower clip is 100-P)")
    p.add_argument("--n-show", type=int, default=0,
                   help="how many patches to draw (0 = all)")
    p.add_argument("--out", default=None,
                   help="output prefix (default: alongside --recon)")
    args = p.parse_args()

    region = parse_region(args.region)
    rec = load_any(args.recon, args.hdu)          # never cropped: already solved
    panels = []
    if args.observed:
        panels.append(("observed", load_any(args.observed, args.hdu, region)))
    panels.append(("this reconstruction", rec))
    if args.compare:
        panels.append((args.compare_label or os.path.basename(args.compare),
                       load_any(args.compare, args.hdu, region)))
    if args.truth:
        panels.append(("truth", load_any(args.truth, args.hdu, region)))

    for name, arr in panels:
        if arr.shape[-2:] != rec.shape[-2:]:
            raise SystemExit(
                f"'{name}' is {arr.shape[-2:]} but --recon is "
                f"{rec.shape[-2:]}. Pass --region to crop it to match.")

    # Gain-match EVERY other panel to the reconstruction, for DISPLAY only.
    # This is not cosmetic: the solver may have run with --match-flux, so its
    # output is in the checkpoint's flux domain (median ~0.02) while a raw
    # --observed frame is in counts (median ~180). Building a shared stretch
    # across those without matching puts one whole panel off the bottom of the
    # scale and renders it solid black.
    ref_idx = next(i for i, (n, _) in enumerate(panels)
                   if n == "this reconstruction")
    for i, (name, arr) in enumerate(panels):
        if i == ref_idx:
            continue
        g = fit_gain(arr, rec)
        note = "; NOT a truth" if (args.compare and name.startswith(
            args.compare_label or os.path.basename(args.compare))) else ""
        panels[i] = (f"{name}\n(x{g:.3g} to this run's scale{note})", arr * g)

    # The reconstruction is the reference: it is the thing being judged, and
    # everything else has just been mapped onto its scale.
    ref_name = "this reconstruction"
    ref_arr = rec

    n = rec.shape[0] if args.n_show <= 0 else min(rec.shape[0], args.n_show)
    base = args.out or os.path.splitext(args.recon)[0]
    written = []

    def norm_and_caption(ref, r, mode):
        if mode == "asinh":
            return (shared_norm(ref, vmax=max(float(ref.max()),
                                              float(rec[r].max()))),
                    f"shared ASINH stretch (from the {ref_name} panel) -- "
                    f"good for faint structure, HIDES bright-end amplitude")
        hi = float(np.percentile(ref, args.linear_pct))
        lo = float(np.percentile(ref, 100.0 - args.linear_pct))
        if hi <= lo:
            hi, lo = float(ref.max()), float(ref.min())
        return (Normalize(vmin=lo, vmax=hi),
                f"shared LINEAR stretch, "
                f"{100 - args.linear_pct:g}-{args.linear_pct:g} "
                f"percentile of the {ref_name} panel -- bright-end "
                f"flux differences show up directly here")

    if args.scale == "combined":
        # One figure, each patch twice: asinh row above, linear row below, same
        # columns. Two separate files make you flip back and forth to answer a
        # question that needs both at once.
        fig, ax = plt.subplots(2 * n, len(panels),
                               figsize=(3.7 * len(panels), 3.6 * 2 * n),
                               squeeze=False)
        for r in range(n):
            for k, mode in enumerate(("asinh", "linear")):
                nrm, _ = norm_and_caption(ref_arr[r], r, mode)
                row = 2 * r + k
                for c, (name, arr) in enumerate(panels):
                    show(ax[row, c], arr[r], name if row == 0 else "", norm=nrm)
                # `show` turns the axis off, taking the ylabel with it.
                ax[row, 0].text(-0.04, 0.5,
                                "ASINH" if k == 0
                                else f"LINEAR p{args.linear_pct:g}",
                                transform=ax[row, 0].transAxes, rotation=90,
                                va="center", ha="right", fontsize=9,
                                fontweight="bold")
        fig.suptitle(f"Each patch twice: ASINH above, LINEAR below, same "
                     f"columns, both scaled from the {ref_name} panel.\n"
                     f"asinh shows faint structure and hides bright-end "
                     f"amplitude; linear (clipped to "
                     f"{100 - args.linear_pct:g}-{args.linear_pct:g} pct) "
                     f"does the reverse.", fontsize=9, y=1.0)
        fig.tight_layout()
        out = f"{base}_combined.png"
        fig.savefig(out, dpi=130)
        plt.close(fig)
        written.append(out)
    else:
        modes = (["asinh", "linear"] if args.scale == "both" else [args.scale])
        for mode in modes:
            fig, ax = plt.subplots(n, len(panels),
                                   figsize=(3.7 * len(panels), 3.6 * n),
                                   squeeze=False)
            for r in range(n):
                nrm, cap = norm_and_caption(ref_arr[r], r, mode)
                for c, (name, arr) in enumerate(panels):
                    show(ax[r, c], arr[r], name if r == 0 else "", norm=nrm)
            fig.suptitle(cap, fontsize=9, y=1.0)
            fig.tight_layout()
            out = f"{base}_{mode}.png"
            fig.savefig(out, dpi=130)
            plt.close(fig)
            written.append(out)

    for w in written:
        print(f"[out] {w}")


if __name__ == "__main__":
    main()
