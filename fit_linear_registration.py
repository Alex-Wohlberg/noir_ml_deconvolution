#!/usr/bin/env python
"""Fit a MAGNITUDE-DEPENDENT registration, not just a constant, and measure
what it buys.

WHY.  `lf_bright_deficit.py` showed the 5-7% deficit at m555 20.0-20.5 is not
incompleteness (we detect 99.8% of the reference's sources there) but sources
crossing the bin edge, driven by a ~0.021 mag tilt that a CONSTANT registration
cannot remove: the matched-pair residual is -0.0118 in-bin against +0.0092 over
all magnitudes.

THE BERKSON TRAP, which decides the whole design.  The response is
`d = m_ours - m_rival`.  Regressing it on `m_rival` puts the rival's noise in
the response with a MINUS sign, so cov = -var(noise) and the fitted slope is
biased negative whether or not a real tilt exists.  Regressing on `m_ours` is
biased the other way.  Either produces a confident tilt out of pure noise.

A PREDICTOR MUST THEREFORE SHARE NO NOISE WITH THE RESPONSE.  The other band
is the natural choice.  But there is a second, practical constraint that the
obvious answer fails:

    a correction expressed in terms of the RIVAL's magnitude is not a
    calibration -- you would need the reference catalogue in hand to apply it
    to your own.

So the fit must be expressed in OUR OWN other band, which is both applicable
standalone and free of the response's dominant noise term.  Several predictors
are fitted below so the slope can be shown to be robust rather than assumed.

WHAT IS CHECKED AFTER APPLYING IT.  A constant shift cannot change nMAD
(translation invariance, verified twice in this project).  A SLOPE IS A STRETCH
AND CAN.  So colour scatter is re-measured, not assumed.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.spatial import cKDTree

A = Path("/home/alex/noir_ml/results/cmd_fullframe/analysis")
CONST = {"joint": (0.2422, 0.1110), "matched": (0.0660, 0.1211)}


def load(arm, cut):
    d = np.load(A / "step2" / f"{arm}_all" / "cmd_catalogues.npz")
    o = {k[5:]: d[k] for k in d if k.startswith("ours_")}
    r = {k[6:]: d[k] for k in d if k.startswith("rival_")}
    for c in (o, r):
        k = (c["db"] >= cut) & (c["dv"] >= cut)
        for key in list(c):
            c[key] = c[key][k]
    return o, r


def mutual_match(o, r, rad=1.5):
    to, tr = cKDTree(np.c_[o["x"], o["y"]]), cKDTree(np.c_[r["x"], r["y"]])
    d_or, j_or = tr.query(np.c_[o["x"], o["y"]])
    _, j_ro = to.query(np.c_[r["x"], r["y"]])
    io = np.arange(len(d_or))
    keep = (d_or < rad) & (j_ro[j_or] == io)
    return io[keep], j_or[keep]


def fit(d, x, label):
    """OLS with a p-value on the slope, plus a bootstrap on both terms."""
    b, a = np.polyfit(x, d, 1)
    res = stats.linregress(x, d)
    rng = np.random.default_rng(0)
    bs = np.array([np.polyfit(x[i], d[i], 1)
                   for i in (rng.integers(0, len(d), len(d))
                             for _ in range(200))])
    span = x.max() - x.min()
    print(f"    {label:34s} slope {b:+.5f}/mag  (+-{bs[:,0].std():.5f})"
          f"  p={res.pvalue:.2e}   over the range: {b*span:+.4f} mag")
    return b, a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="joint", choices=("joint", "matched"))
    ap.add_argument("--cut", type=float, default=100.0)
    ap.add_argument("--rad", type=float, default=1.5)
    args = ap.parse_args()

    o, r = load(args.arm, args.cut)
    io, ir = mutual_match(o, r, args.rad)
    c435, c555 = CONST[args.arm]
    om435, om555 = o["m435"][io] + c435, o["m555"][io] + c555
    rm435, rm555 = r["m435"][ir], r["m555"][ir]
    d435, d555 = om435 - rm435, om555 - rm555
    n = len(io)
    print(f"arm={args.arm}  cut={args.cut:g}  matched pairs {n}")
    print(f"constant-registered residual medians: d435 {np.median(d435):+.4f}"
          f"   d555 {np.median(d555):+.4f}")

    print("\nSLOPE vs PREDICTOR CHOICE  (the first is the usable one)")
    print("  d555 = m555_ours - m555_rival, regressed on:")
    b555, a555 = fit(d555, om435, "our own m435   [USABLE, unbiased]")
    fit(d555, rm435, "rival m435     [unbiased, not usable]")
    fit(d555, rm555, "rival m555     [BERKSON-BIASED]")
    fit(d555, om555, "our own m555   [BERKSON-BIASED]")
    print("  d435 = m435_ours - m435_rival, regressed on:")
    b435, a435 = fit(d435, om555, "our own m555   [USABLE, unbiased]")
    fit(d435, rm555, "rival m555     [unbiased, not usable]")
    fit(d435, rm435, "rival m435     [BERKSON-BIASED]")

    # ---- apply: linear correction in our own other band ------------------
    cm555 = om555 - (a555 + b555 * om435)
    cm435 = om435 - (a435 + b435 * om555)
    print(f"\nAFTER the linear correction (matched pairs):")
    for nm, before, after, riv in (("d435", d435, cm435 - rm435, rm435),
                                   ("d555", d555, cm555 - rm555, rm555)):
        def nmad(v):
            return 1.4826 * np.median(np.abs(v - np.median(v)))
        print(f"  {nm}: median {np.median(before):+.4f} -> "
              f"{np.median(after):+.4f}   nMAD {nmad(before):.4f} -> "
              f"{nmad(after):.4f}")
    colb = (om435 - om555) - (rm435 - rm555)
    cola = (cm435 - cm555) - (rm435 - rm555)
    nm = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))
    print(f"  colour: median {np.median(colb):+.4f} -> {np.median(cola):+.4f}"
          f"   nMAD {nm(colb):.4f} -> {nm(cola):.4f}"
          f"   <-- a SLOPE can move nMAD; a constant cannot")

    # ---- the payoff: the LF ratio, constant vs linear ---------------------
    # apply to the FULL ours catalogue, not just matched pairs
    fo435 = o["m435"] + c435
    fo555 = o["m555"] + c555
    lo555 = fo555 - (a555 + b555 * fo435)
    print(f"\nLF ratio ours/rival by bin, constant vs linear registration:")
    print(f"  {'bin':>14} {'n_rival':>8} {'const':>8} {'linear':>8}")
    for lo in (19.5, 19.75, 20.0, 20.25, 20.5, 20.75, 21.0, 21.25):
        hi = lo + 0.5
        nr = int(((r["m555"] >= lo) & (r["m555"] < hi)).sum())
        nc = int(((fo555 >= lo) & (fo555 < hi)).sum())
        nl = int(((lo555 >= lo) & (lo555 < hi)).sum())
        star = "  <--" if abs(lo - 20.0) < 1e-9 else ""
        print(f"  {lo:6.2f}-{hi:5.2f} {nr:8d} {nc/max(nr,1):8.3f} "
              f"{nl/max(nr,1):8.3f}{star}")
    for name, m in (("constant", fo555), ("linear", lo555)):
        k = (m >= 19.5) & (m < 21.75)
        kr = (r["m555"] >= 19.5) & (r["m555"] < 21.75)
        dev = []
        for lo in np.arange(19.5, 21.75, 0.5):
            nr = int(((r["m555"] >= lo) & (r["m555"] < lo+0.5)).sum())
            no = int(((m >= lo) & (m < lo+0.5)).sum())
            if nr > 50:
                dev.append(no/nr - 1)
        print(f"  {name:>8}: integrated {k.sum()/max(kr.sum(),1):.4f}   "
              f"rms per-bin deviation {np.sqrt(np.mean(np.square(dev))):.4f}")


if __name__ == "__main__":
    main()
