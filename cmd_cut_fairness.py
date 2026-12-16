"""
cmd_cut_fairness.py

Step 2 of the CMD audit: is the --min-dchi2 significance cut applied at EQUAL
PHYSICAL SIGNIFICANCE to us and to the rival, and is there a cut that improves
the ours-vs-rival comparison without manufacturing a colour gradient?

Two corrections are applied before anything is compared:

  REGISTRATION (agent 1).  Our magnitudes are offset from the rival's by a
  constant per band.  ADD these to OUR magnitudes to land on the rival's
  system.  Without this the per-bin LF ratios scatter 0.83-1.93 purely because
  the two luminosity functions are being sampled at shifted magnitudes.

  FAIRNESS (agent 1, finding A).  dchi2 = flux^2 * sum(psf^2) / sigma_obs^2 is
  QUADRATIC in flux, and the rival's fluxes are low by a constant factor in
  each band (its gain was fitted on 128x128 block means, which wash out point
  sources).  A single numerical cut therefore removes a DIFFERENT physical
  significance from each catalogue.  Scaling the rival's dchi2 by
  (1/0.922)^2 = 1.163 in F435W and (1/0.961)^2 = 1.079 in F555W -- equivalently
  cutting it at 404/436 instead of 470/470 -- puts both catalogues on the same
  physical threshold.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ANA = Path("/home/alex/noir_ml/results/cmd_fullframe/analysis/step2")

# ADD to OUR magnitudes to land on the rival's system (agent 1, verified)
REG = {"joint":   {"m435": +0.2422, "m555": +0.1110},
       "matched": {"m435": +0.0660, "m555": +0.1211}}

# multiply the RIVAL's dchi2 by these to put it on our physical scale
FAIR = {"db": 1.163, "dv": 1.079}

# absolute zeropoint (agent 1); common to both catalogues, differentials unaffected
VEGA = {"m435": +4.4775, "m555": +4.5457}


def load(arm):
    z = np.load(ANA / f"{arm}_all" / "cmd_catalogues.npz")
    out = {}
    for n in ("ours", "rival"):
        d = {k: z[f"{n}_{k}"] for k in
             ("m435", "m555", "colour", "x", "y", "db", "dv", "cb", "cv")}
        if n == "ours":                       # put ours on the rival's system
            d["m435"] = d["m435"] + REG[arm]["m435"]
            d["m555"] = d["m555"] + REG[arm]["m555"]
            d["colour"] = d["m435"] - d["m555"]
        out[n] = d
    return out


def cut(d, cb, cv):
    k = (d["db"] >= cb) & (d["dv"] >= cv)
    return {key: v[k] for key, v in d.items()}


def nmad(v):
    return float(1.4826 * np.median(np.abs(v - np.median(v)))) if len(v) else np.nan


def lf(m, edges):
    return np.histogram(m, bins=edges)[0]


def unmatched_frac(ours, rival, r=1.0):
    """fraction of OUR sources with no rival source within r px"""
    if not len(ours["x"]) or not len(rival["x"]):
        return np.nan
    t = cKDTree(np.column_stack([rival["x"], rival["y"]]))
    dd, _ = t.query(np.column_stack([ours["x"], ours["y"]]), k=1,
                    distance_upper_bound=r * (1 + 1e-9))
    return float(np.mean(~(np.isfinite(dd) & (dd <= r))))


def table(ours, rival, edges, label, fh):
    no, nr = lf(ours["m555"], edges), lf(rival["m555"], edges)
    print(f"\n{label}", file=fh)
    print(f"  ours n={len(ours['m555'])}  rival n={len(rival['m555'])}", file=fh)
    print("  m555_cat bin      ours  rival   ratio   med.colour(ours)  "
          "med.colour(rival)", file=fh)
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        so = (ours["m555"] >= lo) & (ours["m555"] < hi)
        sr = (rival["m555"] >= lo) & (rival["m555"] < hi)
        rat = no[i] / nr[i] if nr[i] else np.inf
        co = np.median(ours["colour"][so]) if so.sum() else np.nan
        cr = np.median(rival["colour"][sr]) if sr.sum() else np.nan
        print(f"  {lo:5.2f}-{hi:5.2f}   {no[i]:6d} {nr[i]:6d}  "
              f"{rat:7.3f}   {co:+8.3f}          {cr:+8.3f}", file=fh)
    bo = (ours["m555"] <= 21.5).sum()
    br = (rival["m555"] <= 21.5).sum()
    print(f"  integrated <=21.5:  ours {bo}  rival {br}  "
          f"ratio {bo/br if br else np.inf:.4f}", file=fh)
    print(f"  colour nMAD  ours {nmad(ours['colour']):.4f}  "
          f"rival {nmad(rival['colour']):.4f}", file=fh)
    return no, nr


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ANA / "fairness_report.txt")
    a = p.parse_args()
    edges = np.arange(19.0, 23.5 + 1e-9, 0.5)
    lines = []

    import io
    fh = io.StringIO()

    for arm in ("joint", "matched"):
        D = load(arm)
        print("=" * 78, file=fh)
        print(f"ARM = {arm}   (our mags shifted +{REG[arm]['m435']:.4f} / "
              f"+{REG[arm]['m555']:.4f} onto the rival's system)", file=fh)
        print("=" * 78, file=fh)

        o = cut(D["ours"], 470, 470)
        ru = cut(D["rival"], 470, 470)                      # unfair (as shipped)
        rf = cut(D["rival"], 470 / FAIR["db"], 470 / FAIR["dv"])   # fair

        print(f"\n[FAIRNESS] rival at 470/470 -> {len(ru['m555'])} sources", file=fh)
        print(f"           rival at {470/FAIR['db']:.1f}/{470/FAIR['dv']:.1f} "
              f"(equal physical significance) -> {len(rf['m555'])} sources  "
              f"(+{len(rf['m555'])-len(ru['m555'])}, "
              f"{100*(len(rf['m555'])/len(ru['m555'])-1):+.2f}%)", file=fh)
        # where in magnitude did they land
        au, af = lf(ru["m555"], edges), lf(rf["m555"], edges)
        print("           added sources by m555_cat bin:", file=fh)
        for i in range(len(edges) - 1):
            if af[i] - au[i]:
                print(f"             {edges[i]:5.2f}-{edges[i+1]:5.2f}  "
                      f"+{af[i]-au[i]:4d}  ({au[i]} -> {af[i]})", file=fh)

        table(o, ru, edges, "[BEFORE fairness] ours@470 vs rival@470/470", fh)
        table(o, rf, edges, "[AFTER  fairness] ours@470 vs rival@404/436", fh)
        print(f"\n  unmatched fraction of ours (1px) vs unfair rival: "
              f"{unmatched_frac(o, ru):.4f}", file=fh)
        print(f"  unmatched fraction of ours (1px) vs fair   rival: "
              f"{unmatched_frac(o, rf):.4f}", file=fh)

    txt = fh.getvalue()
    a.out.write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
