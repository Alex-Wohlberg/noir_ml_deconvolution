"""Pooled detection + photometry table for the final_out reconstructions.

completeness_analysis.py answers "what fraction of true sources came back, as
a function of brightness". It cannot answer "how many of the peaks the solver
produced are real", and that is the number that decides whether a high
completeness is a result or an artefact -- a generative sampler can raise
completeness simply by putting more peaks on the image. So this reports
completeness and the SPURIOUS fraction side by side, pooled over all patches
(one 64x64 patch holds too few sources to rank methods on).

Detection, matching and aperture photometry are imported from
completeness_analysis so the two outputs are the same measurement.

Usage:  python final_photometry_table.py [--fits-dir final_out/fits]
"""
import argparse
import csv
import glob
import os
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clipped_stats

sys.path.insert(0, "/home/alex/noir_ml/global/ml-decon/evaluation")
import completeness_analysis as CA


def score(method_dir, truth_dir, args):
    n_truth = n_recon = n_match = 0
    poserr, ratio = [], []
    for rp in sorted(glob.glob(os.path.join(method_dir, "*.fits"))):
        tp = os.path.join(truth_dir, os.path.basename(rp))
        if not os.path.exists(tp):
            continue
        truth = fits.getdata(tp).astype(np.float64)
        recon = fits.getdata(rp).astype(np.float64)
        t_xy = CA.detect(truth, args.truth_nsigma, args.box, args.edge)
        common = None
        if args.threshold_from_truth:
            _, tmed, tstd = sigma_clipped_stats(truth, sigma=3.0)
            common = tmed + args.nsigma * tstd
        r_xy = CA.detect(recon, args.nsigma, args.box, args.edge, thresh=common)
        n_truth += len(t_xy)
        n_recon += len(r_xy)
        if len(t_xy) == 0:
            continue
        m = CA.match(t_xy, r_xy, args.match_radius)
        n_match += len(m)
        for ti, rj in m.items():
            poserr.append(np.hypot(*(r_xy[rj] - t_xy[ti])))
        # forced photometry at the TRUE position, detected sources only, so
        # the ratio is not confounded by centroid disagreement
        if m:
            idx = np.array(sorted(m))
            fi = CA.aper_flux(truth, t_xy[idx], args.aper, args.ann_in, args.ann_out)
            fr = CA.aper_flux(recon, t_xy[idx], args.aper, args.ann_in, args.ann_out)
            good = np.isfinite(fi) & np.isfinite(fr) & (fi > 0)
            ratio.extend((fr[good] / fi[good]).tolist())

    ratio = np.asarray(ratio)
    return dict(
        n_truth=n_truth, n_recon=n_recon,
        completeness=100.0 * n_match / max(n_truth, 1),
        spurious=100.0 * (n_recon - n_match) / max(n_recon, 1),
        poserr=float(np.median(poserr)) if poserr else float("nan"),
        flux_ratio=float(np.median(ratio)) if len(ratio) else float("nan"),
        scatter=float(np.percentile(np.abs(ratio - 1), 68)) if len(ratio) else float("nan"),
        within10=100.0 * np.mean(np.abs(ratio - 1) < 0.10) if len(ratio) else float("nan"),
        within20=100.0 * np.mean(np.abs(ratio - 1) < 0.20) if len(ratio) else float("nan"),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fits-dir", type=Path, default=Path("final_out/fits"))
    p.add_argument("--truth", default="truth")
    p.add_argument("--methods", default="observed,sampler,RED-sharp,RED-phot,ADMM")
    p.add_argument("--nsigma", type=float, default=5.0)
    p.add_argument("--truth-nsigma", type=float, default=2.0)
    p.add_argument("--threshold-from-truth", action="store_true",
                   help="detect every method at the same absolute flux cut "
                        "(med+nsigma*std of the truth patch). Required when a "
                        "sparse/L1 solver is in the comparison.")
    p.add_argument("--box", type=int, default=5)
    p.add_argument("--edge", type=int, default=4)
    p.add_argument("--match-radius", type=float, default=2.5)
    p.add_argument("--aper", type=float, default=3.0)
    p.add_argument("--ann-in", type=float, default=5.0)
    p.add_argument("--ann-out", type=float, default=8.0)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    truth_dir = str(args.fits_dir / args.truth)
    print(f"{'method':<14} {'compl':>7} {'spur':>7} {'N_rec':>6} {'poserr':>7} "
          f"{'flux':>7} {'sct68':>7} {'<10%':>6} {'<20%':>6}")
    rows = []
    for meth in args.methods.split(","):
        r = score(str(args.fits_dir / meth), truth_dir, args)
        r["method"] = meth
        rows.append(r)
        print(f"{meth:<14} {r['completeness']:6.1f}% {r['spurious']:6.1f}% "
              f"{r['n_recon']:6d} {r['poserr']:6.2f}px {r['flux_ratio']:7.3f} "
              f"{r['scatter']:7.3f} {r['within10']:5.1f}% {r['within20']:5.1f}%")

    out = args.out or args.fits_dir.parent / "photometry_table.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["method", "completeness", "spurious",
                                           "n_truth", "n_recon", "poserr",
                                           "flux_ratio", "scatter",
                                           "within10", "within20"])
        w.writeheader(); w.writerows(rows)
    print(f"\nWrote {out}   (truth catalogue: {rows[0]['n_truth']} sources, "
          f"truth-nsigma {args.truth_nsigma}, detect-nsigma {args.nsigma})")


if __name__ == "__main__":
    main()
