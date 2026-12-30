"""
completeness_vs_magerr.py

Completeness vs magnitude error -- the crowded-field diagnostic Knut
described, in the style of the stellar-crowding literature.

The idea
--------
A detection is only scientifically useful if its photometry is good, so
completeness alone overstates performance. Sweeping the DETECTION THRESHOLD
traces out the trade-off:

    low threshold  -> many detections, high completeness, but matches are
                      increasingly chance alignments in a crowded field, so
                      the magnitude error blows up
    high threshold -> few, secure detections, small magnitude error, but low
                      completeness

Each point on the curve is ONE threshold. A method that reaches a given
completeness at a SMALLER magnitude error is genuinely deeper -- that is the
comparison to make between methods, and against the confusion limit.

Per threshold:
  1. detect sources in the reconstruction at that threshold
  2. for every star in the (fixed) truth catalogue, find the nearest
     detected source within --match-radius: that is its "pair"
  3. magnitude error of the pair:  dm = -2.5 log10(f_rec / f_true)
     measured by FORCED aperture photometry, truth flux at the truth
     position and recovered flux at the same position, so centroid error
     does not leak into the flux
  4. completeness = matched / total truth;  sigma_mag = robust scatter of dm

CONFUSION NOTE: these fields hold ~160 sources per 64x64 patch, so ~78% of
the area lies within 2.5px of a real star. At low thresholds a "pair" is
often a neighbour rather than the star itself -- which is exactly the
confusion effect this plot is meant to expose, and why sigma_mag grows.

Usage:
  python completeness_vs_magerr.py \
      --recon "cond_sample_out/*_cond.fits"  --label "conditional sampler" \
      --recon "rw_best/*_reweighted.fits"    --label "reweighted L1" \
      --truth-dir patches/sharp/fits
"""

import argparse
import csv
import glob
import os
import re

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from photutils.detection import find_peaks
from photutils.centroids import centroid_com
from photutils.aperture import CircularAperture, CircularAnnulus, aperture_photometry


SUFFIX = re.compile(r"_(cond|condpnp|graikos|pnp|sgpnp|diffpnp|deconv|"
                    r"reweighted|l1only|spaced|linear|strength)\.fits$")


def detect(img, nsigma, box=5, edge=4, thresh=None):
    """`thresh` overrides the per-image cut -- see completeness_analysis.detect.
    A sparse/L1 solver's mostly-zero output collapses its own sigma-clipped
    std and so gets detected at half everyone else's flux threshold."""
    _, med, std = sigma_clipped_stats(img, sigma=3.0)
    t = med + nsigma * std if thresh is None else thresh
    tbl = find_peaks(img, threshold=t, box_size=box)
    if tbl is None or len(tbl) == 0:
        return np.empty((0, 2))
    H, W = img.shape
    r = box // 2
    out = []
    for row in tbl:
        x0, y0 = int(row["x_peak"]), int(row["y_peak"])
        if x0 < edge or x0 >= W - edge or y0 < edge or y0 >= H - edge:
            continue
        sub = np.clip(img[y0 - r:y0 + r + 1, x0 - r:x0 + r + 1] - med, 0, None)
        if sub.sum() <= 0:
            out.append((x0, y0)); continue
        cx, cy = centroid_com(sub)
        out.append((x0 - r + cx, y0 - r + cy))
    return np.asarray(out, dtype=float)


def aper_flux(img, xy, r=3.0, r_in=5.0, r_out=8.0):
    if len(xy) == 0:
        return np.array([])
    ap = CircularAperture(xy, r=r)
    an = CircularAnnulus(xy, r_in=r_in, r_out=r_out)
    phot = aperture_photometry(img, ap)
    bkg = []
    for m in an.to_mask(method="center"):
        v = m.multiply(img)
        v = v[m.data > 0] if v is not None else np.array([])
        bkg.append(np.median(v) if len(v) else 0.0)
    return np.asarray(phot["aperture_sum"]) - np.asarray(bkg) * ap.area


def robust_sigma(a):
    """1.4826 * MAD -- insensitive to the few wild outliers that chance
    pairings produce at low thresholds."""
    a = np.asarray(a)
    a = a[np.isfinite(a)]
    if a.size < 3:
        return np.nan
    return float(1.4826 * np.median(np.abs(a - np.median(a))))


def curve_for(pattern, truth_dir, args):
    """Points of (sigma_mag, completeness), binned by TRUE MAGNITUDE.

    Binning by magnitude is what makes the curve DECREASING, matching the
    crowded-field literature: bright stars are both easy to detect (high
    completeness) and well measured (small sigma_mag); faint/blended stars
    are missed AND badly measured. Both axes are driven by the same
    underlying quantity -- the star's brightness relative to the confusion
    background -- so the curve traces how far down that sequence a method
    stays usable.

    Sweeping the detection threshold shifts the whole sequence, giving the
    spread of points seen in the reference figure. Pass a SINGLE --thresholds
    value to get one clean falling sequence per method instead of a cloud:
    with many thresholds overlaid, a high threshold contributes faint bins at
    low completeness whose few survivors are (by selection) well measured, so
    points land at small sigma_mag and low completeness and fill in the
    upper-left-to-lower-left region that the sequence would otherwise leave
    empty.
    """
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"no files matched {pattern}")
    cache = []
    for rp in files:
        tp = os.path.join(truth_dir, SUFFIX.sub(".fits", os.path.basename(rp)))
        if not os.path.exists(tp):
            continue
        truth = fits.getdata(tp).astype(np.float64)
        recon = fits.getdata(rp).astype(np.float64)
        if truth.shape != recon.shape:
            continue
        t_xy = detect(truth, args.truth_nsigma, args.box, args.edge)
        if len(t_xy) == 0:
            continue
        f_true = aper_flux(truth, t_xy, args.aper, args.ann_in, args.ann_out)
        f_rec = aper_flux(recon, t_xy, args.aper, args.ann_in, args.ann_out)
        _, tmed, tstd = sigma_clipped_stats(truth, sigma=3.0)
        cache.append((recon, t_xy, f_true, f_rec, tmed, tstd))
    print(f"  {len(cache)} patches, "
          f"{sum(len(c[1]) for c in cache)} truth stars")

    pts = []
    for ns in args.thresholds:
        mags, det_flag, dmags = [], [], []
        for recon, t_xy, f_true, f_rec, tmed, tstd in cache:
            common = tmed + ns * tstd if args.threshold_from_truth else None
            r_xy = detect(recon, ns, args.box, args.edge, thresh=common)
            # --pair-photometry: measure the flux AT THE PAIRED DETECTION.
            # Only meaningful once we know which detections were paired, so
            # the fluxes are measured per patch, per threshold.
            f_at_pair = (aper_flux(recon, r_xy, args.aper, args.ann_in,
                                   args.ann_out)
                         if (args.pair_photometry and len(r_xy)) else None)
            for i, t in enumerate(t_xy):
                ft = f_true[i]
                if not (ft > 0):
                    continue
                if len(r_xy):
                    dd = np.hypot(r_xy[:, 0] - t[0], r_xy[:, 1] - t[1])
                    j = int(np.argmin(dd)); hit = dd[j] <= args.match_radius
                else:
                    j, hit = -1, False
                mags.append(-2.5 * np.log10(ft))
                det_flag.append(hit)
                # WHICH flux counts as "recovered" for this star:
                #   forced (default) -- aperture on the recon at the TRUE
                #     position. Isolates how well the flux was reconstructed
                #     THERE; immune to centroid error.
                #   pair            -- aperture on the recon at the PAIRED
                #     DETECTION's position. This is Knut's version: if the
                #     nearest detection is actually a neighbour, you measure
                #     the NEIGHBOUR, so sigma_mag carries the confusion error
                #     of having mis-identified the star. Larger, and the more
                #     honest number when confusion is the thing being probed.
                if args.pair_photometry:
                    fr = f_at_pair[j] if (hit and f_at_pair is not None
                                          and j >= 0) else np.nan
                else:
                    fr = f_rec[i]
                dmags.append(-2.5 * np.log10(fr / ft)
                             if (hit and np.isfinite(fr) and fr > 0)
                             else np.nan)
        mags = np.asarray(mags); det_flag = np.asarray(det_flag)
        dmags = np.asarray(dmags)
        if len(mags) < args.nbins * 3:
            continue
        edges = np.percentile(mags, np.linspace(0, 100, args.nbins + 1))
        for a, b in zip(edges[:-1], edges[1:]):
            m = (mags >= a) & (mags < b)
            if m.sum() < 8:
                continue
            comp = det_flag[m].mean()
            sig = robust_sigma(dmags[m & det_flag])
            if np.isfinite(sig):
                pts.append((sig, comp, ns, 0.5 * (a + b),
                            np.sqrt(max(comp * (1 - comp), 1e-9) / m.sum())))
    return pts


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--recon", action="append", required=True)
    p.add_argument("--label", action="append", default=None)
    p.add_argument("--truth-dir", default="patches/sharp/fits")
    p.add_argument("--truth-nsigma", type=float, default=5.0,
                   help="FIXED threshold defining the truth catalogue "
                        "(the completeness denominator)")
    p.add_argument("--thresholds", type=float, nargs="+",
                   default=[1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0,
                            10.0, 13.0, 16.0, 20.0, 25.0, 30.0],
                   help="detection thresholds (sigma) swept for the RECON")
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
    p.add_argument("--nbins", type=int, default=8,
                   help="magnitude bins per threshold")
    p.add_argument("--pair-photometry", action="store_true",
                   help="measure the recovered flux at the PAIRED DETECTION "
                        "rather than at the true position. Captures the "
                        "confusion error of pairing with a neighbouring star "
                        "(Knut's version); the default forced-at-truth "
                        "measurement removes centroid/misidentification "
                        "effects and so reads lower.")
    p.add_argument("--benchmark", default=None, metavar="SIGMA,COMPL",
                   help="mark a reference point, e.g. '0.2,0.5' for the "
                        "standard crowded-field confusion limit (50%% "
                        "completeness at sigma_mag 0.2). A method is better "
                        "than the benchmark if its curve passes ABOVE it.")
    p.add_argument("--out-dir", default="magerr_out")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    labels = args.label or [f"run {i+1}" for i in range(len(args.recon))]
    if len(labels) != len(args.recon):
        raise SystemExit("give one --label per --recon")

    fig, ax = plt.subplots(figsize=(7.8, 6.4))
    rows = []
    markers = ["o", "s", "^", "D", "v"]
    for j, (pat, lab) in enumerate(zip(args.recon, labels)):
        print(f"[{lab}]  {pat}")
        pts = curve_for(pat, args.truth_dir, args)
        if not pts:
            print("    no usable bins"); continue
        sig = np.array([p[0] for p in pts]); comp = np.array([p[1] for p in pts])
        ns = np.array([p[2] for p in pts]); mag = np.array([p[3] for p in pts])
        err = np.array([p[4] for p in pts])
        ax.errorbar(sig, comp, yerr=err, fmt=markers[j % len(markers)],
                    ms=5, lw=0, elinewidth=0.8, capsize=2, alpha=0.75,
                    label=lab)
        # Join the bins belonging to the SAME threshold, ordered bright ->
        # faint. Without this the magnitude sequence is invisible as soon as
        # more than one threshold is plotted, and the figure reads as an
        # unstructured cloud.
        col = ax.lines[-1].get_color() if ax.lines else None
        for t in np.unique(ns):
            k = ns == t
            o = np.argsort(mag[k])
            ax.plot(sig[k][o], comp[k][o], "-", lw=1.0, alpha=0.35, color=col)
        # 50% crossing: the largest sigma_mag still reaching 50% completeness
        ok = comp >= 0.5
        if ok.any():
            # Report the MAGNITUDE of that bin too. Without it the sigma_mag
            # value is uninterpretable across methods -- reaching 50% at a
            # small sigma_mag can mean good photometry or a shallow limit.
            i50 = np.where(ok)[0][np.argmax(sig[ok])]
            print(f"    completeness >= 50% out to sigma_mag = "
                  f"{sig[i50]:.3f}  (that bin is mag {mag[i50]:.2f}; "
                  f"fainter bins fall below)")
        for a, b, c, m2 in zip(sig, comp, ns, mag):
            rows.append(dict(method=lab, sigma_mag=a, completeness=b,
                             nsigma=c, true_mag=m2))
        print(f"    {len(pts)} points;  sigma_mag "
              f"{sig.min():.3f}-{sig.max():.3f}")

    ax.axhline(0.5, color="k", ls="--", lw=1, alpha=0.6)
    if args.benchmark:
        bs, bc = (float(v) for v in args.benchmark.split(","))
        ax.plot([bs], [bc], "*", ms=20, color="k", zorder=5,
                label=f"confusion limit ({bc:.0%} @ $\\sigma_{{\\rm mag}}$"
                      f"={bs:g})")
        ax.axvline(bs, color="k", ls=":", lw=1, alpha=0.5)
    ax.set_xlabel(r"$\sigma_{\mathrm{magnitude}}$  (robust scatter of "
                  r"$-2.5\log_{10}(f_{\rm rec}/f_{\rm true})$)")
    ax.set_ylabel("Completeness")
    ax.set_ylim(-0.02, 1.02)
    nt = len(args.thresholds)
    sweep = (f"{nt} detection thresholds overlaid" if nt > 1
             else f"detection at {args.thresholds[0]:g}$\\sigma$")
    # NOT "up-and-left is better": sigma_mag is the parametric variable, not
    # a quality axis. Two methods at the same sigma_mag are being compared at
    # DIFFERENT magnitudes (the better-photometry method reaches that
    # sigma_mag only in a fainter bin), so a diagonal reading is meaningless.
    # The valid comparison is vertical: at fixed sigma_mag, higher completeness.
    ax.set_title("Completeness vs magnitude error\n"
                 f"(each point = one magnitude bin; {sweep}; "
                 "at fixed $\\sigma_{\\rm mag}$, higher is better)",
                 fontsize=11)
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    fig.tight_layout()
    png = os.path.join(args.out_dir, "completeness_vs_magerr.png")
    fig.savefig(png, dpi=140); plt.close(fig)

    with open(os.path.join(args.out_dir, "completeness_vs_magerr.csv"),
              "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["method", "sigma_mag",
                                           "completeness", "nsigma",
                                           "true_mag"])
        w.writeheader(); w.writerows(rows)
    print(f"\nWrote {png}")


if __name__ == "__main__":
    main()
