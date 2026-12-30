#!/usr/bin/env python3
"""Rank ADMM sweep arms AGAINST the seed envelope, not against each other.

THE RULE THIS FILE EXISTS TO ENFORCE
------------------------------------
`noir-ml-admm-seed-envelope`: ADMM with --renoise is seed-chaotic per pixel,
and the seed-to-seed spread is COMPARABLE TO THE ARM-TO-ARM DIFFERENCES. The
full-frame t_max comparison is the worked example -- 75 vs 188 moved colour MAD
by 0.005-0.011, which looked like a result until the envelope was asked for.

So every number below is reported as `mean +- sd over seeds`, and a variant is
called a WIN only when its mean clears the baseline by more than the pooled
spread. Anything inside the envelope is reported as TIE, however pretty the
point estimate. This is the same discipline that the sky-aug no-op control
enforced at the checkpoint level -- without it, "a clean 2.1-point win".

WHAT IS SCORED, and why these and not RMSE
------------------------------------------
  colour MAD        the CMD's own tightness; no rival needed
  vs-rival nMAD     per-star colour disagreement on 1-px matches
  d435 / d555 nMAD  which band carries it -- the two have different fixes
  N                 depth, at a FIXED cut so it is comparable
  matched%          fraction of our catalogue the rival also found

Deliberately NOT scored: ||Ax-b||. Minimising the data residual is a degenerate
objective here -- it is U-shaped in prior strength and its optimum is worse
than doing nothing (`noir-ml-rmse-is-a-degenerate-objective`).

Usage:
    python admm_sweep_analyze.py --sweep-dir admm_sweep
    python admm_sweep_analyze.py --sweep-dir admm_sweep --cut 100
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

NMAD = 1.4826


def nmad(v):
    v = v[np.isfinite(v)]
    return float(NMAD * np.median(np.abs(v - np.median(v)))) if len(v) else np.nan


def score(npz_path, radius=1.0):
    """Every metric for one (arm, seed) cell."""
    z = np.load(npz_path)
    o = {k[5:]: z[k] for k in z if k.startswith("ours_")}
    r = {k[6:]: z[k] for k in z if k.startswith("rival_")}
    t = cKDTree(np.column_stack([r["x"], r["y"]]))
    dd, ii = t.query(np.column_stack([o["x"], o["y"]]), k=1,
                     distance_upper_bound=radius * (1 + 1e-9))
    ok = np.isfinite(dd) & (dd <= radius)
    j = ii[ok]
    return dict(
        n=float(len(o["m555"])),
        colour_mad=nmad(o["colour"]),
        vs_rival=nmad(o["colour"][ok] - r["colour"][j]),
        d435=nmad(o["m435"][ok] - r["m435"][j]),
        d555=nmad(o["m555"][ok] - r["m555"][j]),
        offset=float(np.median(o["colour"][ok] - r["colour"][j])),
        matched=100.0 * float(ok.mean()),
    )


METRICS = [("n", "N", +1), ("colour_mad", "colMAD", -1),
           ("vs_rival", "vsRival", -1), ("d435", "d435", -1),
           ("d555", "d555", -1), ("offset", "offset", 0),
           ("matched", "matched%", +1)]


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sweep-dir", type=Path, default=Path("admm_sweep"))
    p.add_argument("--cut", type=float, default=470.0)
    p.add_argument("--radius", type=float, default=1.0)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()

    cells = {}
    pat = re.compile(r"^(?P<name>.+)_s(?P<seed>\d+)$")
    for d in sorted(a.sweep_dir.glob("*_s*")):
        m = pat.match(d.name)
        if not m:
            continue
        npz = d / f"cmd_cut{a.cut:g}" / "cmd_catalogues.npz"
        if not npz.exists():
            continue
        cells.setdefault(m["name"], {})[int(m["seed"])] = score(npz, a.radius)

    if "baseline" not in cells:
        raise SystemExit(
            f"no baseline cells under {a.sweep_dir} at cut {a.cut:g}.\n"
            f"Run phase 1 first:  ./run_admm_sweep.sh baseline && "
            f"./run_admm_sweep.sh measure")

    def agg(name):
        rows = cells[name]
        return ({k: float(np.mean([r[k] for r in rows.values()]))
                 for k, _, _ in METRICS},
                {k: float(np.std([r[k] for r in rows.values()], ddof=1))
                 if len(rows) > 1 else np.nan
                 for k, _, _ in METRICS},
                len(rows))

    bmu, bsd, bn = agg("baseline")

    print("=" * 100)
    print(f"ADMM SWEEP -- full-frame two-band, dchi2 >= {a.cut:g}, "
          f"{a.radius:g} px match")
    print("=" * 100)

    if bn < 2:
        print(f"\n!! baseline has {bn} seed. THE ENVELOPE IS UNMEASURED and "
              f"nothing below can be\n   ranked. Run more seeds before "
              f"reading any difference as real.\n")
    else:
        print(f"\nPHASE 1 -- THE ENVELOPE  (baseline, {bn} seeds)")
        print("  this is the resolution limit of the whole sweep; a variant "
              "must beat it to count")
        print(f"  {'metric':>10}{'mean':>12}{'sd':>10}{'sd/mean':>10}")
        for k, lab, _ in METRICS:
            rel = abs(bsd[k] / bmu[k]) * 100 if bmu[k] else np.nan
            print(f"  {lab:>10}{bmu[k]:12.4f}{bsd[k]:10.4f}{rel:9.1f}%")

    print(f"\nPHASE 2 -- VARIANTS vs baseline   "
          f"(delta, and whether it clears the envelope)")
    print(f"  {'arm':>11}{'seeds':>6}", end="")
    for _, lab, _ in METRICS:
        print(f"{lab:>11}", end="")
    print()

    verdicts = {}
    for name in sorted(cells):
        if name == "baseline":
            continue
        mu, sd, n = agg(name)
        print(f"  {name:>11}{n:6d}", end="")
        v = {}
        for k, lab, better in METRICS:
            d = mu[k] - bmu[k]
            # pooled spread of the two arms' means; a difference inside it is
            # not resolvable with this many seeds
            pooled = np.sqrt(np.nansum([bsd[k] ** 2 / max(bn, 1),
                                        sd[k] ** 2 / max(n, 1)]))
            if better == 0 or not np.isfinite(pooled) or pooled == 0:
                tag = " "
            elif abs(d) <= pooled:
                tag = "="
            else:
                tag = "+" if d * better > 0 else "-"
            v[k] = tag
            print(f"{d:>+10.4f}{tag}", end="")
        print()
        verdicts[name] = v

    print("\n  + beats the envelope   - loses to it   = inside it (TIE)")
    print("  'offset' is a zero point and is calibratable, so it is reported "
          "but never scored.")

    wins = [n for n, v in verdicts.items()
            if v.get("vs_rival") == "+" or v.get("colour_mad") == "+"]
    print("\n" + "-" * 100)
    if wins:
        print(f"CLEARS THE ENVELOPE on a colour metric: {', '.join(wins)}")
    else:
        print("NOTHING clears the envelope on a colour metric.")
        print("That is a result, not a failure: it says the solver is at its "
              "ceiling on this\nconfiguration and the remaining headroom is in "
              "the prior, not in these knobs.")
    print("-" * 100)

    if a.out:
        a.out.write_text(json.dumps(
            {n: {s: r for s, r in c.items()} for n, c in cells.items()},
            indent=2, default=float))
        print(f"\n[out] {a.out}")


if __name__ == "__main__":
    main()
