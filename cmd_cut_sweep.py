"""
cmd_cut_sweep.py

Sweep --min-dchi2 in POST (db/dv are now persisted by cmd_forced.py) for both
arms and both rival treatments:

    "unfair"  rival cut at the SAME NUMBER as ours (as shipped)
    "fair"    rival cut at cut/1.163 (F435W), cut/1.079 (F555W) -- equal
              physical significance, correcting for its block-mean gain

and report, per cut: counts, the registered per-bin LF ratio, the integrated
ratio brighter than m555_cat 21.5, the unmatched fraction, the per-bin MEDIAN
COLOUR (to expose the diagonal selection: a per-band cut makes faint-m555 stars
need a bright m435 to pass, which drags the faint bins BLUE), and colour nMAD.
"""
import io
from pathlib import Path

import numpy as np

from cmd_cut_fairness import (ANA, FAIR, REG, cut, lf, load, nmad,
                              unmatched_frac)

CUTS = [100, 200, 300, 470, 700, 1000, 1500, 2200, 3300, 5000]
EDGES = np.arange(19.0, 23.5 + 1e-9, 0.5)
BINLAB = [f"{EDGES[i]:.1f}-{EDGES[i+1]:.1f}" for i in range(len(EDGES) - 1)]


def main():
    fh = io.StringIO()
    for arm in ("joint", "matched"):
        D = load(arm)
        for mode in ("unfair", "fair"):
            print("=" * 118, file=fh)
            print(f"ARM={arm}  RIVAL CUT={mode}"
                  + ("  (rival at cut/1.163, cut/1.079)" if mode == "fair"
                     else "  (rival at the same number as ours)"), file=fh)
            print("=" * 118, file=fh)
            hdr = (f"{'cut':>5} {'n_ours':>7} {'n_riv':>7} {'int<=21.5':>9} "
                   f"{'unmat':>6} {'nMADo':>6} {'nMADr':>6} | "
                   + " ".join(f"{b:>11}" for b in BINLAB[:8]))
            print(hdr, file=fh)
            print("-" * len(hdr), file=fh)
            rows_colour = []
            for c in CUTS:
                o = cut(D["ours"], c, c)
                r = (cut(D["rival"], c, c) if mode == "unfair"
                     else cut(D["rival"], c / FAIR["db"], c / FAIR["dv"]))
                no, nr = lf(o["m555"], EDGES), lf(r["m555"], EDGES)
                bo = (o["m555"] <= 21.5).sum()
                br = (r["m555"] <= 21.5).sum()
                rat = " ".join(
                    f"{no[i]/nr[i]:11.3f}" if nr[i] else f"{'  -/0':>11}"
                    for i in range(8))
                print(f"{c:5d} {len(o['m555']):7d} {len(r['m555']):7d} "
                      f"{bo/br if br else np.nan:9.4f} "
                      f"{unmatched_frac(o, r):6.3f} "
                      f"{nmad(o['colour']):6.4f} {nmad(r['colour']):6.4f} | "
                      f"{rat}", file=fh)
                # per-bin median colour of OURS
                mc = []
                for i in range(8):
                    s = (o["m555"] >= EDGES[i]) & (o["m555"] < EDGES[i + 1])
                    mc.append(np.median(o["colour"][s]) if s.sum() else np.nan)
                rows_colour.append((c, mc, len(o["m555"])))

            print(f"\n  OUR MEDIAN COLOUR per m555_cat bin "
                  f"(diagonal-selection check):", file=fh)
            print(f"  {'cut':>5} " + " ".join(f"{b:>11}" for b in BINLAB[:8])
                  + "   span(21.0-21.5 -> 22.0-22.5)", file=fh)
            for c, mc, n in rows_colour:
                span = mc[5 - 1] if False else None
                d = mc[6] - mc[4] if np.isfinite(mc[6]) and np.isfinite(mc[4]) \
                    else np.nan
                print(f"  {c:5d} " + " ".join(
                    f"{v:+11.3f}" if np.isfinite(v) else f"{'-':>11}"
                    for v in mc) + f"   {d:+.3f}", file=fh)
            print("", file=fh)

    txt = fh.getvalue()
    (ANA / "cut_sweep.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
