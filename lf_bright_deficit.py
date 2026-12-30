#!/usr/bin/env python
"""Why do we find 5-7% FEWER sources than the reference at m555 20.0-20.5?

THE FACT.  After zero-point registration and at any significance cut, the
luminosity-function ratio ours/rival sits at 0.946 (joint) / 0.925 (matched) in
the m555 20.0-20.5 bin, while every other well-populated bin lands within +-7%
of unity.  It is the only discrepancy that survived the step-0/1/2 audit, and it
is at the BRIGHT end, where detection should be easy.

THE DECOMPOSITION.  A per-bin count deficit has exactly three sources, and they
call for completely different fixes:

  (1) NON-DETECTION   -- the reference has a source there and we find nothing.
                         A real completeness failure.
  (2) MIGRATION       -- we detect it but assign a magnitude that moves it out
                         of the bin.  A photometry problem, not a detection one.
                         Registration removes a CONSTANT offset; a magnitude
                         -DEPENDENT tilt or extra scatter still migrates sources.
  (3) BLENDING        -- two reference sources land on one of ours (or vice
                         versa), so the counts differ without anything missing.

Measured by cross-matching and then asking, of the reference sources IN the
bin, how many we matched and where our magnitudes put them.

TRAPS OBSERVED (all three cost a wrong conclusion earlier in this project):
  * Register the zero points BEFORE binning. A 0.11 mag offset turns into a
    spurious 1.4x count ratio on a steep LF.
  * Rank/bin each catalogue by ITS OWN magnitudes when asking "how many are in
    this bin", and by the OTHER's when asking "what happened to these objects".
  * Quote real/false counts, never a bare ratio.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

A = Path("/home/alex/noir_ml/results/cmd_fullframe/analysis")
# registration: ADD to our catalogue magnitudes to land on the rival's system
REG = {"joint": (0.2422, 0.1110), "matched": (0.0660, 0.1211)}


def load(arm, cut):
    d = np.load(A / "step2" / f"{arm}_all" / "cmd_catalogues.npz")
    o = {k[5:]: d[k] for k in d if k.startswith("ours_")}
    r = {k[6:]: d[k] for k in d if k.startswith("rival_")}
    for c in (o, r):
        k = (c["db"] >= cut) & (c["dv"] >= cut)
        for key in list(c):
            c[key] = c[key][k]
    d435, d555 = REG[arm]
    o["m435"] = o["m435"] + d435
    o["m555"] = o["m555"] + d555
    return o, r


def mutual_match(o, r, rad):
    """mutual-nearest cross-match; returns index arrays into o and r."""
    to, tr = cKDTree(np.c_[o["x"], o["y"]]), cKDTree(np.c_[r["x"], r["y"]])
    d_or, j_or = tr.query(np.c_[o["x"], o["y"]])      # each ours -> nearest rival
    d_ro, j_ro = to.query(np.c_[r["x"], r["y"]])      # each rival -> nearest ours
    io = np.arange(len(d_or))
    keep = (d_or < rad) & (j_ro[j_or] == io)
    return io[keep], j_or[keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="joint", choices=("joint", "matched"))
    ap.add_argument("--cut", type=float, default=100.0)
    ap.add_argument("--rad", type=float, default=1.5)
    ap.add_argument("--lo", type=float, default=20.0)
    ap.add_argument("--hi", type=float, default=20.5)
    args = ap.parse_args()

    o, r = load(args.arm, args.cut)
    io, ir = mutual_match(o, r, args.rad)
    print(f"arm={args.arm}  cut={args.cut:g}  radius={args.rad} px")
    print(f"ours {len(o['m555'])}   rival {len(r['m555'])}   matched {len(io)}")

    # ---- the headline ratio, and its stability to the bin edges ----------
    print(f"\nLF ratio ours/rival, registered, by bin edge choice:")
    print(f"  {'bin':>14} {'n_ours':>8} {'n_rival':>8} {'ratio':>8}")
    for lo in (19.5, 19.75, 20.0, 20.25, 20.5, 20.75, 21.0):
        hi = lo + 0.5
        no = int(((o["m555"] >= lo) & (o["m555"] < hi)).sum())
        nr = int(((r["m555"] >= lo) & (r["m555"] < hi)).sum())
        flag = "  <-- the bin" if abs(lo - args.lo) < 1e-9 else ""
        print(f"  {lo:6.2f}-{hi:5.2f} {no:8d} {nr:8d} "
              f"{no/max(nr,1):8.3f}{flag}")

    # ---- decomposition of the bin --------------------------------------
    lo, hi = args.lo, args.hi
    in_r = (r["m555"] >= lo) & (r["m555"] < hi)        # rival sources in the bin
    in_o = (o["m555"] >= lo) & (o["m555"] < hi)        # ours in the bin
    nr, no = int(in_r.sum()), int(in_o.sum())

    matched_r = np.zeros(len(r["m555"]), bool); matched_r[ir] = True
    matched_o = np.zeros(len(o["m555"]), bool); matched_o[io] = True

    # of the rival's bin members: matched or not, and where we put them
    r_bin_matched = in_r & matched_r
    r_bin_lost = in_r & ~matched_r
    # our magnitude for each matched rival source
    omag = np.full(len(r["m555"]), np.nan)
    omag[ir] = o["m555"][io]
    stayed = r_bin_matched & (omag >= lo) & (omag < hi)
    went_bright = r_bin_matched & (omag < lo)
    went_faint = r_bin_matched & (omag >= hi)

    print(f"\nDECOMPOSITION of the {lo}-{hi} bin  (rival has {nr}, we have {no},"
          f" deficit {no-nr:+d} = {100*(no/max(nr,1)-1):+.1f}%)")
    print(f"  of the rival's {nr} sources in this bin:")
    print(f"    we matched and kept in-bin   {int(stayed.sum()):6d} "
          f"({100*stayed.sum()/max(nr,1):5.1f}%)")
    print(f"    we matched, migrated BRIGHT  {int(went_bright.sum()):6d} "
          f"({100*went_bright.sum()/max(nr,1):5.1f}%)")
    print(f"    we matched, migrated FAINT   {int(went_faint.sum()):6d} "
          f"({100*went_faint.sum()/max(nr,1):5.1f}%)")
    print(f"    NOT DETECTED at all          {int(r_bin_lost.sum()):6d} "
          f"({100*r_bin_lost.sum()/max(nr,1):5.1f}%)   <-- real incompleteness")

    # what fills our version of the bin
    o_bin_matched = in_o & matched_o
    o_bin_new = in_o & ~matched_o
    rmag = np.full(len(o["m555"]), np.nan)
    rmag[io] = r["m555"][ir]
    came_in = o_bin_matched & ~((rmag >= lo) & (rmag < hi))
    print(f"  of OUR {no} sources in this bin:")
    print(f"    matched, rival also in-bin   {int((o_bin_matched & ~came_in).sum()):6d}")
    print(f"    matched, migrated IN         {int(came_in.sum()):6d}")
    print(f"    no rival counterpart         {int(o_bin_new.sum()):6d}")

    net = (int(came_in.sum()) + int(o_bin_new.sum())
           - int(went_bright.sum()) - int(went_faint.sum())
           - int(r_bin_lost.sum()))
    print(f"  net change predicted {net:+d}  vs measured {no-nr:+d}")

    # ---- is it photometry?  the matched-pair magnitude residual ----------
    dm = o["m555"][io] - r["m555"][ir]
    sel = in_r[ir]
    print(f"\nPHOTOMETRY of the matched pairs IN the bin "
          f"(ours - rival, after registration):")
    print(f"  median {np.median(dm[sel]):+.4f}  nMAD "
          f"{1.4826*np.median(np.abs(dm[sel]-np.median(dm[sel]))):.4f}  "
          f"n={int(sel.sum())}")
    print(f"  all magnitudes: median {np.median(dm):+.4f}  nMAD "
          f"{1.4826*np.median(np.abs(dm-np.median(dm))):.4f}")
    print(f"  => a nonzero MEDIAN here is a magnitude-dependent tilt that the"
          f" constant registration cannot remove")

    # ---- blending check: do two rival sources share one of ours? ---------
    cnt = np.bincount(ir, minlength=len(r["m555"]))
    to = cKDTree(np.c_[o["x"], o["y"]])
    pairs = to.query_ball_point(np.c_[r["x"][in_r], r["y"][in_r]], args.rad)
    multi = sum(1 for p in pairs if len(p) > 1)
    print(f"\nBLENDING: rival sources in-bin with >1 of ours within "
          f"{args.rad} px: {multi} / {nr} ({100*multi/max(nr,1):.1f}%)")


if __name__ == "__main__":
    main()
