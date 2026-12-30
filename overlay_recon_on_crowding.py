#!/usr/bin/env python3
"""
overlay_recon_on_crowding.py

Put the MEASURED completeness and photometric scatter of a reconstruction on
top of the crowding/completeness curves PREDICTED from a star catalogue.

THE ZEROPOINT IS FITTED, NOT KNOWN. Our magnitudes are instrumental
(-2.5 log10 flux); the catalogue's are calibrated. m31b.out does NOT register
to m31bK50.fits -- tested four ways (scale, axis swap, both flips, and a crop
offset by FFT cross-correlation, best 0.0189 against a 2nd-best 0.0174, i.e.
flat). The two are most likely different REALISATIONS of the same simulation:
same luminosity function and density, different star placement. So the only
available cross-calibration is statistical -- shift our LF until it overlies the
catalogue's, on the bright bins where our detection is complete. That gives
ZP = 25.03 with 0.169 dex rms, so the horizontal placement carries roughly
+/- 0.3 mag of systematic uncertainty. Do not read fine structure off the x
axis.

WHICH OVERLAY MEANS WHAT
------------------------
* SCATTER (left axis) is the meaningful one. compCrowdError predicts a
  photometric error in magnitudes; phot_scatter_mag measures a photometric
  error in magnitudes. Same quantity, same units -- the comparison is direct,
  and it answers "are we at the confusion floor or above it".
* COMPLETENESS (right axis) is weaker, because the two curves have DIFFERENT
  DENOMINATORS. The predicted curve is the fraction of ALL stars detectable at
  that beam. Ours is the fraction of TRUTH-IMAGE DETECTIONS recovered -- and the
  truth image is the un-blurred ideal, which reaches far deeper than any 3 px
  beam. They are not the same question; treat the overlay as indicative.

Run:
    python overlay_recon_on_crowding.py \
        --crowd m31b_crowd/m31b_K_crowd.txt \
        --bench mentor_m31_new/bench/binned.csv \
        --zp 25.03 --out m31b_crowd/overlay.png
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CP = Path("/home/alex/noir_ml/global/ml-decon/evaluation/crowding_pred")
sys.path.insert(0, str(CP))
from fit_completeness import completeness_model          # noqa: E402

F0, SIGMA0, SIGMA_S = 0.5, 0.2359, 0.1238
PALETTE = ["#e87ba4", "#eda100", "#008300", "#7a3fb5"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--crowd", required=True, help="<prefix>_<band>_crowd.txt")
    p.add_argument("--bench", required=True, help="photometry_benchmark binned.csv")
    p.add_argument("--zp", type=float, required=True,
                   help="instrumental -> calibrated offset, from the LF match")
    p.add_argument("--zp-err", type=float, default=0.3,
                   help="systematic uncertainty on --zp, drawn as a bar")
    p.add_argument("--methods", nargs="+", default=None)
    p.add_argument("--band", default="K")
    p.add_argument("--out", default="overlay.png")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)

    cols = np.loadtxt(a.crowd, unpack=True)
    mag, cnt, dens, sig = cols[:4]
    comp = (np.clip(cols[4], 0, 1) if len(cols) >= 5
            else np.clip(completeness_model(sig, F0, SIGMA0, SIGMA_S), 0, 1))
    k = cnt > 0
    peak = np.argmax(np.where(k, sig, -np.inf))
    k = k & (np.arange(len(mag)) <= peak)     # rising branch only

    rows = list(csv.DictReader(open(a.bench)))
    methods = a.methods or sorted({r["method"] for r in rows})

    fig, ax = plt.subplots(figsize=(9.6, 6.0))
    ax2 = ax.twinx()

    ax.plot(mag[k], sig[k], "-", color="0.25", lw=2.2,
            label=f"predicted crowding error ({a.band}, Olsen+2003)")
    ax2.plot(mag[k], comp[k], "--", color="0.25", lw=1.8,
             label="predicted completeness")

    for i, m in enumerate(methods):
        rs = [r for r in rows if r["method"] == m]
        if not rs:
            continue
        mm = np.array([float(r["mag_mid"]) for r in rs]) + a.zp
        cc = np.array([float(r["completeness"]) for r in rs]) / 100.0
        ss = np.array([float(r["phot_scatter_mag"]) for r in rs])
        c = PALETTE[i % len(PALETTE)]
        good = np.isfinite(ss) & (ss > 0)
        ax.plot(mm[good], ss[good], "o-", color=c, ms=4, lw=1.6,
                label=f"{m}  (measured scatter)")
        ax2.plot(mm, cc, "s--", color=c, ms=3.5, lw=1.3, alpha=0.85)

    # the zeropoint bar: everything measured slides together by this much
    y0 = ax.get_ylim()[0] * 2.2
    ax.errorbar([mag[k].mean()], [y0], xerr=[a.zp_err], fmt="none",
                ecolor="0.45", capsize=4, lw=1.4)
    ax.annotate(f"ZP systematic ±{a.zp_err:.1f} mag\n(measured curves slide together)",
                (mag[k].mean(), y0), textcoords="offset points", xytext=(0, 8),
                ha="center", fontsize=8, color="0.35")

    ax.set_yscale("log")
    ax.set_xlabel(f"{a.band} magnitude   (instrumental + {a.zp:.2f})")
    ax.set_ylabel("photometric error (mag) — solid / circles")
    ax2.set_ylabel("completeness — dashed / squares")
    ax2.set_ylim(-0.02, 1.05)
    ax.grid(color="0.88", lw=0.6)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center left", fontsize=8)
    ax.set_title("m31bK50 reconstruction vs the crowding limit predicted from "
                 "m31b.out\n(zeropoint from a statistical LF match — the "
                 "catalogue does not register to the frame)", fontsize=10)
    fig.tight_layout()
    fig.savefig(a.out, dpi=140)
    print(f"wrote {a.out}")

    # where does each method sit relative to the predicted floor?
    print(f"\n{'method':26s} {'K':>6s} {'measured':>9s} {'predicted':>10s} {'ratio':>6s}")
    for m in methods:
        rs = [r for r in rows if r["method"] == m]
        for r in rs:
            mm = float(r["mag_mid"]) + a.zp
            ss = float(r["phot_scatter_mag"])
            if not np.isfinite(ss) or ss <= 0 or mm > mag[k].max():
                continue
            pr = float(np.interp(mm, mag[k], sig[k]))
            print(f"{m:26s} {mm:6.2f} {ss:9.4f} {pr:10.4f} {ss/pr:6.2f}")


if __name__ == "__main__":
    main()
