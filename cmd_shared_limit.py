"""
cmd_shared_limit.py

The resolution of the "faint excess" question.

ESTABLISHED HERE (not assumed):
  dchi2 = flux^2 * sum(psf^2) / sigma_obs^2 is QUADRATIC in flux, so
      m = const - 1.25 * log10(dchi2)
  exactly.  Measured slopes: -1.2494/-1.2499 (ours), -1.2355/-1.2519 (rival),
  against a theory slope of -1.25.  **--min-dchi2 is a per-band MAGNITUDE CUT.**

  The RAW const agrees between the two catalogues to 0.005 mag (F435W) and
  0.025 mag (F555W).  So the same NUMERICAL cut truncates both at the same RAW
  magnitude -- but their raw magnitude systems differ by the registration
  offset, so on the COMMON system the two truncation magnitudes differ by
  exactly that offset.  The "unfair cut" of agent 1's finding (A) is not a
  separate effect from registration; it IS registration, seen through the cut.

  Consequence: agent 1's 1.163/1.079 rescaling removes only the RIVAL's
  apportioned share of the offset (0.082/0.043 mag).  OUR share (0.164/0.068
  mag, i.e. our reconstruction carrying ~15.9% too much F435W flux) still buys
  us a deeper cut.  The fully fair cut equalises the REGISTERED magnitude
  limits, which means raising OUR cut by 10^(delta/1.25).

THE RECOMMENDED ALTERNATIVE:
  do not use dchi2 to set the depth at all.  Cut both catalogues loosely (so
  the cut is not the binding constraint anywhere in the compared range), then
  truncate BOTH at a SHARED magnitude limit in the registered system.  That
  compares the two luminosity functions over a range where neither is
  truncated, which is the only range where the comparison means anything.
"""
import io

import numpy as np

from cmd_cut_fairness import (ANA, FAIR, REG, cut, lf, load, nmad,
                              unmatched_frac)

EDGES = np.arange(19.0, 23.0 + 1e-9, 0.5)


def zp_consts(d):
    """the per-band const in  m = const - 1.25*log10(dchi2)"""
    return {b: float(np.polyfit(np.log10(d[k]), d[b], 1)[1])
            for b, k in (("m435", "db"), ("m555", "dv"))}


def mag_limit(const, c):
    return const - 1.25 * np.log10(c)


def surviving_frac(full, c, edges):
    """what fraction of the cut-0 catalogue survives cut c, per m555 bin --
    i.e. is the cut binding in this bin?"""
    k = (full["db"] >= c) & (full["dv"] >= c)
    tot = lf(full["m555"], edges)
    sur = lf(full["m555"][k], edges)
    return np.where(tot > 0, sur / np.maximum(tot, 1), np.nan)


def lf_table(o, r, edges, fh, label):
    no, nr = lf(o["m555"], edges), lf(r["m555"], edges)
    print(f"  {label}", file=fh)
    print(f"    {'bin':>11} {'ours':>7} {'rival':>7} {'ratio':>7} "
          f"{'medcol_o':>9} {'medcol_r':>9}", file=fh)
    for i in range(len(edges) - 1):
        so = (o["m555"] >= edges[i]) & (o["m555"] < edges[i + 1])
        sr = (r["m555"] >= edges[i]) & (r["m555"] < edges[i + 1])
        rat = no[i] / nr[i] if nr[i] else np.nan
        print(f"    {edges[i]:5.2f}-{edges[i+1]:5.2f} {no[i]:7d} {nr[i]:7d} "
              f"{rat:7.3f} "
              f"{np.median(o['colour'][so]) if so.sum() else np.nan:+9.3f} "
              f"{np.median(r['colour'][sr]) if sr.sum() else np.nan:+9.3f}",
              file=fh)
    return no, nr


def main():
    fh = io.StringIO()
    for arm in ("joint", "matched"):
        D = load(arm)
        co, cr = zp_consts(D["ours"]), zp_consts(D["rival"])
        print("=" * 90, file=fh)
        print(f"ARM = {arm}", file=fh)
        print("=" * 90, file=fh)
        print(f"  registered dchi2->mag const  ours "
              f"m435 {co['m435']:.4f} m555 {co['m555']:.4f}", file=fh)
        print(f"                               rival "
              f"m435 {cr['m435']:.4f} m555 {cr['m555']:.4f}", file=fh)
        dlt = {b: co[b] - cr[b] for b in ("m435", "m555")}
        fac = {b: 10 ** (dlt[b] / 1.25) for b in ("m435", "m555")}
        print(f"  delta (ours-rival)  m435 {dlt['m435']:+.4f}  "
              f"m555 {dlt['m555']:+.4f}  ->  our cut must be x"
              f"{fac['m435']:.4f} / x{fac['m555']:.4f} to equalise the "
              f"registered magnitude limit", file=fh)

        # ---- the three cut conventions, all at base 470 -------------------
        conv = {
            "unfair      ours 470/470   rival 470/470":
                (cut(D["ours"], 470, 470), cut(D["rival"], 470, 470)),
            "fair-rival  ours 470/470   rival 404/436   (agent 1)":
                (cut(D["ours"], 470, 470),
                 cut(D["rival"], 470 / FAIR["db"], 470 / FAIR["dv"])),
            f"fair-both   ours {470*fac['m435']:.0f}/{470*fac['m555']:.0f}   "
            f"rival 470/470   (equal registered mag limit)":
                (cut(D["ours"], 470 * fac["m435"], 470 * fac["m555"]),
                 cut(D["rival"], 470, 470)),
        }
        for lab, (o, r) in conv.items():
            print(f"\n[{lab}]", file=fh)
            print(f"    n_ours {len(o['m555'])}  n_rival {len(r['m555'])}  "
                  f"faint limit ours {o['m555'].max():.3f} "
                  f"rival {r['m555'].max():.3f}", file=fh)
            bo = (o["m555"] <= 21.5).sum()
            br = (r["m555"] <= 21.5).sum()
            print(f"    integrated <=21.5 ratio {bo/br:.4f}   "
                  f"unmatched(1px) {unmatched_frac(o, r):.4f}   "
                  f"colour nMAD ours {nmad(o['colour']):.4f} "
                  f"rival {nmad(r['colour']):.4f}", file=fh)
            lf_table(o, r, EDGES, fh, "per-bin LF:")

        # ---- is a loose cut binding? -------------------------------------
        print(f"\n[cut-binding check] fraction of the cut-0 catalogue that "
              f"survives, per m555 bin", file=fh)
        print(f"    {'bin':>11} " + " ".join(f"c={c:<6d}" for c in
                                             (100, 200, 470)), file=fh)
        so = {c: surviving_frac(D["ours"], c, EDGES) for c in (100, 200, 470)}
        sr = {c: surviving_frac(D["rival"], c, EDGES) for c in (100, 200, 470)}
        for i in range(len(EDGES) - 1):
            print(f"    {EDGES[i]:5.2f}-{EDGES[i+1]:5.2f} "
                  + " ".join(f"o{so[c][i]:.3f}/r{sr[c][i]:.3f}"
                             for c in (100, 200, 470)), file=fh)

        # ---- the recommendation: shared magnitude limit -------------------
        print(f"\n[RECOMMENDED]  loose cut (100/100, non-binding brighter "
              f"than ~22.0) + a SHARED registered magnitude limit", file=fh)
        o100, r100 = cut(D["ours"], 100, 100), cut(D["rival"], 100, 100)
        for M in (21.0, 21.5, 22.0):
            oo = {k: v[o100["m555"] <= M] for k, v in o100.items()}
            rr = {k: v[r100["m555"] <= M] for k, v in r100.items()}
            print(f"\n  --- shared limit m555_cat <= {M:.1f} ---", file=fh)
            print(f"    n_ours {len(oo['m555'])}  n_rival {len(rr['m555'])}  "
                  f"RATIO {len(oo['m555'])/len(rr['m555']):.4f}   "
                  f"unmatched(1px) {unmatched_frac(oo, rr):.4f}", file=fh)
            print(f"    colour nMAD ours {nmad(oo['colour']):.4f}  "
                  f"rival {nmad(rr['colour']):.4f}   median colour ours "
                  f"{np.median(oo['colour']):+.4f} rival "
                  f"{np.median(rr['colour']):+.4f}", file=fh)
            ed = np.arange(19.0, M + 1e-9, 0.5)
            if len(ed) > 1:
                lf_table(oo, rr, ed, fh, "per-bin LF:")
        print("", file=fh)

    txt = fh.getvalue()
    (ANA / "shared_limit.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
