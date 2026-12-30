"""
photometry_diagrams.py

The two standard photometric diagnostics, for L1 / sampler / ADMM on one set
of axes:

  (1) COMPLETENESS vs INPUT MAGNITUDE, with the 50% limiting magnitude marked
      per method. This is the number that says how deep a method actually
      goes; aggregate completeness hides it because it is dominated by the
      bright end where everything succeeds.

  (2) RECOVERED vs TRUE FLUX for matched sources, plus the flux RATIO binned
      by magnitude. Panel 2 shows whether a method is on the 1:1 line at all;
      panel 3 shows where it stops being, which is always the faint end.

Every method is detected at ONE ABSOLUTE THRESHOLD taken from the truth patch
(`detect(..., thresh=...)`). This is not optional. completeness_analysis's
default cut is med + nsigma*sigma_clipped_std OF THE IMAGE ITSELF, and an L1
solution is ~75% exact zeros, so its std collapses and its own 5-sigma cut
lands at less than half the truth's. Scored that way L1 appears to match ADMM
on completeness; on a common cut it is ~7 pp below. Photometry compared across
methods with per-image thresholds is meaningless.

Magnitudes are instrumental: m = -2.5*log10(flux) + ZP, so FAINTER IS LARGER
and the x-axis is inverted to match the usual convention.

Usage:
  python photometry_diagrams.py --out-dir photom_out
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/alex/noir_ml/global/ml-decon/evaluation")
import completeness_analysis as CA

from red_pnp_deconvolve import TorchNorm


def collect(recon, truth, thresh_scale=5.0, truth_nsigma=2.0, box=5, edge=4,
            match_radius=2.5, aper=3.0, ann_in=5.0, ann_out=8.0):
    """Pooled per-source records. Returns (true_flux, recon_flux, matched)."""
    tf_all, rf_all, matched = [], [], []
    for b in range(truth.shape[0]):
        # ONE absolute cut, derived from the truth patch, applied to both
        from astropy.stats import sigma_clipped_stats
        _, med_t, std_t = sigma_clipped_stats(truth[b], sigma=3.0)
        cut = med_t + thresh_scale * std_t

        t_xy = CA.detect(truth[b], truth_nsigma, box, edge)
        r_xy = CA.detect(recon[b], box=box, edge=edge, thresh=cut)
        if len(t_xy) == 0:
            continue
        m = CA.match(t_xy, r_xy, match_radius)
        fi = CA.aper_flux(truth[b], t_xy, aper, ann_in, ann_out)
        fr_all = (CA.aper_flux(recon[b], t_xy, aper, ann_in, ann_out)
                  if len(t_xy) else np.array([]))
        for i in range(len(t_xy)):
            if not np.isfinite(fi[i]) or fi[i] <= 0:
                continue
            tf_all.append(fi[i])
            rf_all.append(fr_all[i] if np.isfinite(fr_all[i]) else np.nan)
            matched.append(i in m)
    return (np.asarray(tf_all), np.asarray(rf_all), np.asarray(matched, bool))


def limit_mag(centres, comp):
    """Magnitude where the completeness curve crosses 50%, LINEARLY
    INTERPOLATED between bin centres.

    Snapping to a bin edge instead makes every method report the same limit
    whenever they happen to cross inside one bin -- which is exactly what
    10 bins did here (all three returned 1.979). Interpolating recovers the
    real ordering.
    """
    c = np.asarray(comp, float)
    x = np.asarray(centres, float)
    ok = np.isfinite(c)
    x, c = x[ok], c[ok]
    below = np.where(c < 50.0)[0]
    if len(below) == 0:
        return float(x[-1])          # never drops below 50% in range
    i = below[0]
    if i == 0:
        return float(x[0])           # already below 50% at the bright end
    x0, x1, c0, c1 = x[i - 1], x[i], c[i - 1], c[i]
    if c0 == c1:
        return float(x1)
    return float(x0 + (c0 - 50.0) * (x1 - x0) / (c0 - c1))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path,
                   default=Path("/home/alex/noir_ml/global/ml-decon/data/m31bK50"))
    p.add_argument("--zeropoint", type=float, default=0.0)
    p.add_argument("--nbins", type=int, default=10)
    p.add_argument("--out-dir", type=Path, default=Path("photom_out"))
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    inorm = TorchNorm(json.loads((args.data_dir / "norm.json").read_text())["ideal"])
    truth = inorm.inverse(torch.from_numpy(
        np.load(args.data_dir / "val_ideal.npy")[:16]).double()).numpy()[:, 0]

    methods = {
        "FISTA-L1":  np.load("l1_out/l1_best.npz")["fista_0.006"],
        "sampler":   np.load("final_out/sampler_variants.npz")["samp_eta0"],
        "ADMM":      np.load("admm_tune_out/recon_renoise_eta0.npy"),
    }
    colors = {"FISTA-L1": "tab:orange", "sampler": "tab:green", "ADMM": "tab:blue"}

    data = {}
    for nm, img in methods.items():
        tf, rf, mt = collect(img, truth)
        data[nm] = (tf, rf, mt)
        print(f"{nm:<10} {len(tf)} truth sources, {mt.sum()} matched "
              f"({100*mt.mean():.1f}%)")

    tf0 = data["ADMM"][0]
    mag_all = -2.5 * np.log10(tf0) + args.zeropoint
    edges = np.linspace(np.percentile(mag_all, 1), np.percentile(mag_all, 99),
                        args.nbins + 1)
    ctr = 0.5 * (edges[:-1] + edges[1:])

    fig, ax = plt.subplots(1, 3, figsize=(17.5, 5.2))

    # ---- panel 1: completeness vs magnitude ----
    rows = []
    for nm, (tf, rf, mt) in data.items():
        mag = -2.5 * np.log10(tf) + args.zeropoint
        comp, n = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            s = (mag >= lo) & (mag < hi)
            comp.append(mt[s].mean() * 100 if s.sum() >= 5 else np.nan)
            n.append(int(s.sum()))
        lim = limit_mag(ctr, comp)
        ax[0].plot(ctr, comp, "o-", color=colors[nm], lw=1.8, ms=4,
                   label=f"{nm}  (50% at {lim:.2f})")
        if np.isfinite(lim):
            ax[0].axvline(lim, color=colors[nm], ls=":", lw=1, alpha=0.7)
        rows.append({"method": nm, "mag50": lim,
                     "completeness_all": 100 * mt.mean()})
    ax[0].axhline(50, color="k", lw=0.8, ls="--")
    ax[0].set_xlabel("input instrumental magnitude  (fainter →)")
    ax[0].set_ylabel("completeness  [%]")
    ax[0].set_title("completeness vs magnitude\n(common absolute detection cut)",
                    fontsize=10)
    ax[0].invert_xaxis(); ax[0].grid(alpha=0.3); ax[0].legend(fontsize=8)

    # ---- panel 2: recovered vs true flux ----
    lo_f = np.nanpercentile(tf0, 0.5); hi_f = np.nanmax(tf0) * 1.5
    ax[1].plot([lo_f, hi_f], [lo_f, hi_f], "k--", lw=1, label="1:1")
    for nm, (tf, rf, mt) in data.items():
        ok = mt & np.isfinite(rf) & (rf > 0)
        ax[1].scatter(tf[ok], rf[ok], s=7, alpha=0.35, color=colors[nm],
                      edgecolor="none", label=nm)
    ax[1].set_xscale("log"); ax[1].set_yscale("log")
    ax[1].set_xlim(lo_f, hi_f); ax[1].set_ylim(lo_f, hi_f)
    ax[1].set_xlabel("true aperture flux"); ax[1].set_ylabel("recovered flux")
    ax[1].set_title("recovered vs true flux (matched sources)", fontsize=10)
    ax[1].grid(alpha=0.3); ax[1].legend(fontsize=8)

    # ---- panel 3: flux ratio vs magnitude ----
    ax[2].axhline(1.0, color="k", lw=0.9)
    ax[2].fill_between([edges[0], edges[-1]], 0.9, 1.1, color="0.85",
                       alpha=0.5, zorder=0, label="±10%")
    for nm, (tf, rf, mt) in data.items():
        mag = -2.5 * np.log10(tf) + args.zeropoint
        ok = mt & np.isfinite(rf) & (rf > 0)
        med, lo_b, hi_b = [], [], []
        for l, h in zip(edges[:-1], edges[1:]):
            s = ok & (mag >= l) & (mag < h)
            if s.sum() >= 5:
                r = rf[s] / tf[s]
                med.append(np.median(r))
                lo_b.append(np.percentile(r, 16)); hi_b.append(np.percentile(r, 84))
            else:
                med.append(np.nan); lo_b.append(np.nan); hi_b.append(np.nan)
        ax[2].plot(ctr, med, "o-", color=colors[nm], lw=1.8, ms=4, label=nm)
        ax[2].fill_between(ctr, lo_b, hi_b, color=colors[nm], alpha=0.15)
    ax[2].set_xlabel("input instrumental magnitude  (fainter →)")
    ax[2].set_ylabel("recovered / true flux")
    ax[2].set_ylim(0.3, 1.9)
    ax[2].set_title("flux consistency vs magnitude\n(median, 16–84 band)",
                    fontsize=10)
    ax[2].invert_xaxis(); ax[2].grid(alpha=0.3); ax[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(args.out_dir / "photometry_diagrams.png", dpi=130)
    plt.close(fig)

    with open(args.out_dir / "mag_limits.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader()
        w.writerows(rows)
    print(f"\n{'method':<12}{'50% mag limit':>16}{'completeness':>15}")
    for r in rows:
        print(f"{r['method']:<12}{r['mag50']:>16.3f}{r['completeness_all']:>14.1f}%")
    print(f"\nWrote {args.out_dir}/photometry_diagrams.png, mag_limits.csv")


if __name__ == "__main__":
    main()
