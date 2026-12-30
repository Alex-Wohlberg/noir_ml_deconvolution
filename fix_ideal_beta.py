#!/usr/bin/env python3
"""Repair the asinh beta of a generated dataset whose ideal is sparse.

core/normalize.py sets  beta = asinh_softening * sigma_clipped_std  with a
`or 1.0` fallback. That fallback fires whenever the sigma-clipped std is
EXACTLY zero, which happens for an ideal that is point sources on exact zero
(m3201newK is 91% zeros, so the clipped std is 0). beta then lands ~96x too
large, the asinh is nearly linear over the whole flux range, and every source
is crushed toward z=0 -- the "over-exposed mess".

m31bK50's ideal never hit this because it has a smooth nonzero background
(7% zeros), giving a real clipped std of 0.0105.

The transform is exactly invertible, so this repairs the saved dataset in
place rather than regenerating: invert with the bad params, refit beta from
the NONZERO pixels, re-apply. beta is chosen as the median nonzero flux, which
is what m31's beta works out to relative to its own data (m31: beta 0.0105 vs
nonzero median 0.0086, i.e. ~1.2x).
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def inverse_asinh(z, p):
    s = z * (p["hi_s"] - p["lo_s"]) + p["lo_s"]
    return p["median"] + p["beta"] * np.sinh(s)


def forward_asinh(x, p):
    s = np.arcsinh((x - p["median"]) / p["beta"])
    return (s - p["lo_s"]) / (p["hi_s"] - p["lo_s"])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--which", default="ideal", choices=["ideal", "observed"])
    ap.add_argument("--beta", type=float, default=None,
                    help="override; default = median of nonzero flux")
    ap.add_argument("--beta-scale", type=float, default=1.0,
                    help="multiply the derived beta (bigger = more compression)")
    ap.add_argument("--hi-s", type=float, default=None, metavar="S",
                    help="override the TOP of the asinh span. Needed when the "
                         "frame is SATURATED: hi_s = asinh((max-median)/beta) "
                         "uses the clipped ceiling, not the real peak, so the "
                         "span comes out short and every mid-brightness pixel "
                         "lands too high (Klong span 7.44 vs m31's 11.25, and "
                         "the frame reads 'super bright'). Raising hi_s assumes "
                         "a true peak above the ceiling: for Klong, 7.50 puts "
                         "p99 where m31's sits.")
    ap.add_argument("--match-span-to", default=None, metavar="DIR",
                    help="pick --hi-s automatically so this dataset's p99 lands "
                         "at the p99 of DIR's matching array")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    D = Path(args.data_dir)
    norms = json.loads((D / "norm.json").read_text())
    p = norms[args.which]
    if p["method"] != "asinh":
        raise SystemExit(f"{args.which} is '{p['method']}', not asinh")

    arrs = {s: np.load(D / f"{s}_{args.which}.npy") for s in ("train", "val")}
    flux = {s: inverse_asinh(a.astype(np.float64), p) for s, a in arrs.items()}

    nz = flux["train"][flux["train"] > 0]
    beta = args.beta if args.beta is not None else float(np.median(nz)) * args.beta_scale
    lo = float(min(f.min() for f in flux.values()))
    hi = float(max(f.max() for f in flux.values()))
    med = float(p["median"]) if args.which == "observed" else 0.0
    lo_s = float(np.arcsinh((lo - med) / beta))
    hi_s = float(np.arcsinh((hi - med) / beta))

    if args.match_span_to:
        # Solve for the hi_s that puts THIS array's p99 at the reference's p99.
        ref = np.load(Path(args.match_span_to) / f"val_{args.which}.npy")
        z_ref = float(np.percentile(ref, 99))
        s99 = float(np.arcsinh((np.percentile(flux["val"], 99) - med) / beta))
        hi_s = (s99 - lo_s) / max(z_ref, 1e-12) + lo_s
        print(f"[{args.which}] --match-span-to {args.match_span_to}: "
              f"reference p99 z = {z_ref:.4f} -> hi_s {hi_s:.4f}")
    elif args.hi_s is not None:
        hi_s = float(args.hi_s)

    new = {"method": "asinh", "median": med, "beta": beta,
           "lo_s": lo_s, "hi_s": hi_s}
    print(f"[{args.which}] span {hi_s - lo_s:.4f} "
          f"(was {p['hi_s'] - p['lo_s']:.4f})")

    print(f"[{args.which}] old beta {p['beta']:.6g}  ->  new beta {beta:.6g}")
    print(f"[{args.which}] flux range {lo:.6g} .. {hi:.6g}   "
          f"nonzero median {float(np.median(nz)):.6g}")
    for s in ("train", "val"):
        z = forward_asinh(flux[s], new)
        q = np.percentile(z, [1, 50, 99, 99.9])
        print(f"   {s}: z p1/p50/p99/p99.9 = " + " ".join(f"{v:.4f}" for v in q)
              + f"   zero {100 * (z <= 0).mean():.2f}%  max {z.max():.4f}")
        if not args.dry_run:
            np.save(D / f"{s}_{args.which}.npy", z.astype(np.float32))

    if args.dry_run:
        print("[dry-run] nothing written")
        return
    bak = D / "norm.json.bak"
    if not bak.exists():
        shutil.copy(D / "norm.json", bak)
    norms[args.which] = new
    (D / "norm.json").write_text(json.dumps(norms, indent=2))
    print(f"[out] rewrote {D}/norm.json (backup at {bak.name}) and "
          f"{{train,val}}_{args.which}.npy")


if __name__ == "__main__":
    main()
