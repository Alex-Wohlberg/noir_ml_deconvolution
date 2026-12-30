#!/usr/bin/env python3
"""
plot_crowd_completeness.py

Crowding error AND predicted completeness vs magnitude, from the
`<prefix>_<band>_crowd.txt` files that crowding_lf.py writes.

Our copy of crowding_lf.py (2026-08-26) emits FOUR columns
(mag_center, count, N_per_deg2, crowd_error) and no completeness. A later
revision on the mentor's `crowding_pred` branch adds a fifth. This script
handles both: it uses column 5 when present, and otherwise applies the
Rathore+2025 Eq. 5 tanh law with the constants fit_completeness.py produced
from Olsen+2003 Fig. 14.

Run:
    python crowding_lf.py m31b.out --binsize 0.25 --prefix out/m31b
    python plot_crowd_completeness.py out/m31b --bands J H K \
        --out out/m31b_crowd_completeness.png
"""
import argparse
import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CP = Path("/home/alex/noir_ml/global/ml-decon/evaluation/crowding_pred")
sys.path.insert(0, str(CP))
from fit_completeness import completeness_model            # noqa: E402

# fit_completeness.py's cached output against Olsen+2003 Fig. 14 (left panel)
F0, SIGMA0, SIGMA_S = 0.5, 0.2359, 0.1238
COLORS = {"I": "#7a3fb5", "J": "#1f77b4", "H": "#ff7f0e", "K": "#2ca02c"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("prefix", help="the --prefix given to crowding_lf.py")
    p.add_argument("--bands", nargs="+", default=["J", "H", "K"])
    p.add_argument("--title", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--bench", default=None,
                   help="photometry_benchmark binned.csv to overlay: measured "
                        "photometric scatter (circles, left axis) and measured "
                        "completeness (squares, right axis)")
    p.add_argument("--zp", type=float, default=None,
                   help="instrumental -> calibrated offset for --bench. Our "
                        "magnitudes are instrumental and m31b.out does NOT "
                        "register to m31bK50.fits, so this comes from a "
                        "statistical LF match (25.03 for m31bK50, +/- ~0.3 mag "
                        "systematic). The measured curves all slide together "
                        "with it")
    p.add_argument("--methods", nargs="+", default=None)
    p.add_argument("--colors", nargs="+", default=None,
                   help="one colour per --methods entry, so a method keeps the "
                        "colour it had in a figure that plotted more of them")
    p.add_argument("--comp-valid", type=float, default=0.5,
                   help="shade the region where the LAST band's predicted "
                        "completeness falls below this. The crowding error "
                        "keeps being emitted past that point, but it then "
                        "describes stars the model itself calls undetectable, "
                        "so measured/predicted ratios there are meaningless. "
                        "0 disables the shading")
    p.add_argument("--mag-max", type=float, default=None,
                   help="drop bins fainter than this. The predicted sigma FALLS "
                        "again past the LF peak because compCrowdError "
                        "integrates from the faint end and the integral "
                        "truncates at the catalogue's own limit -- completeness "
                        "then springs back to 1 and the curve is meaningless "
                        "there. Default: cut at the sigma peak, use --mag-max "
                        "inf to keep everything")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    pref = Path(a.prefix)
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    ax2 = ax.twinx()

    for band in a.bands:
        f = pref.parent / f"{pref.name}_{band}_crowd.txt"
        if not f.exists():
            print(f"  ! missing {f}")
            continue
        cols = np.loadtxt(f, unpack=True)
        mag, cnt, dens, sig = cols[:4]
        comp = (np.clip(cols[4], 0, 1) if len(cols) >= 5
                else np.clip(completeness_model(sig, F0, SIGMA0, SIGMA_S), 0, 1))

        # seeing is recorded in the file header, e.g. "seeing=0.00884 arcsec"
        see = ""
        for line in open(f):
            if not line.startswith("#"):
                break
            if "seeing=" in line:
                see = line.split("seeing=")[1].split(",")[0].strip()

        k = cnt > 0
        if a.mag_max is None:
            peak = np.argmax(np.where(k, sig, -np.inf))
            k = k & (np.arange(len(mag)) <= peak)
        elif np.isfinite(a.mag_max):
            k = k & (mag <= a.mag_max)

        c = COLORS.get(band, None)
        ax.plot(mag[k], sig[k], "-", color=c, lw=1.8,
                label=f"{band} (seeing {see})")
        ax2.plot(mag[k], comp[k], "--", color=c, lw=1.6)
        half = np.interp(0.5, comp[k][::-1], mag[k][::-1]) if (comp[k] < 0.5).any() else np.nan
        print(f"  {band}: seeing {see:>10s}  sigma peak {sig[k].max():.4f}  "
              f"50% completeness at mag {half:.2f}")

    # ---- optional overlay: what a reconstruction actually MEASURED ----------
    # Only the SCATTER comparison is like-for-like: compCrowdError predicts a
    # photometric error in magnitudes and phot_scatter_mag measures one. The
    # completeness curves have different DENOMINATORS -- predicted is the
    # fraction of ALL stars detectable at that beam, measured is the fraction of
    # TRUTH-IMAGE detections recovered, and the truth image is unblurred. Read
    # the squares as indicative only.
    if a.bench:
        if a.zp is None:
            sys.exit("--bench needs --zp (see its help)")
        import csv
        rows = list(csv.DictReader(open(a.bench)))
        methods = a.methods or sorted({r["method"] for r in rows})
        mcol = a.colors or ["#e6194b", "#911eb4", "#f58231", "#000075"]
        for i, m in enumerate(methods):
            rs = [r for r in rows if r["method"] == m]
            if not rs:
                print(f"  ! no rows for method {m!r}")
                continue
            mm = np.array([float(r["mag_mid"]) for r in rs]) + a.zp
            cc = np.array([float(r["completeness"]) for r in rs]) / 100.0
            ss = np.array([float(r["phot_scatter_mag"]) for r in rs])
            g = np.isfinite(ss) & (ss > 0)
            col = mcol[i % len(mcol)]
            ax.plot(mm[g], ss[g], "o-", color=col, ms=4.5, lw=1.8, zorder=5,
                    label=f"{m} — MEASURED")
            ax2.plot(mm, cc, "s--", color=col, ms=4, lw=1.5, alpha=0.9, zorder=5)
        print(f"  overlay: {len(methods)} method(s), instrumental + {a.zp:.2f}")

    # ---- mark where the PREDICTION stops meaning anything --------------------
    # compCrowdError keeps returning a crowding error at magnitudes where its
    # own completeness law has already gone to zero -- i.e. for stars the same
    # model says are undetectable at that beam. Measured/predicted ratios there
    # are not "we beat the floor by 3x", they are a comparison against an
    # extrapolation. Shade it so the ratio is never read off that region.
    if a.comp_valid > 0:
        band0 = a.bands[-1]
        f0 = pref.parent / f"{pref.name}_{band0}_crowd.txt"
        if f0.exists():
            c0 = np.loadtxt(f0, unpack=True)
            mg, ct, sg0 = c0[0], c0[1], c0[3]
            cm = (np.clip(c0[4], 0, 1) if len(c0) >= 5
                  else np.clip(completeness_model(sg0, F0, SIGMA0, SIGMA_S), 0, 1))
            kk = ct > 0
            bad = mg[kk][cm[kk] < a.comp_valid]
            if len(bad):
                ax.axvspan(bad.min(), mg[kk].max(), color="#d9534f", alpha=0.09,
                           zorder=0)
                ax.text(bad.min(), ax.get_ylim()[1], "  predicted completeness"
                        f" < {a.comp_valid:g}\n  (prediction not meaningful)",
                        va="top", ha="left", fontsize=8, color="#a33")
                print(f"  prediction marked invalid for {band0} fainter than "
                      f"mag {bad.min():.2f} (predicted completeness < "
                      f"{a.comp_valid:g})")

    ax.set_yscale("log")
    ax.set_xlabel("Magnitude")
    ax.set_ylabel("Crowding error (mag)")
    ax2.set_ylabel("Predicted completeness (dashed)")
    ax2.set_ylim(-0.02, 1.02)
    ax.grid(color="0.88", lw=0.6)
    ax.legend(loc="center left", fontsize=9)
    ax.set_title(a.title or f"Predicted crowding errors and completeness: "
                            f"{pref.name}")
    fig.tight_layout()
    out = a.out or str(pref) + "_crowd_completeness.png"
    fig.savefig(out, dpi=140)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
