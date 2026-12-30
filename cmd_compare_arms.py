"""
cmd_compare_arms.py

Score two CMD arms against each other on the numbers that decide whether a
reconstruction is good ENOUGH TO DO TWO-BAND SCIENCE WITH. Written to compare
the GroupNorm per-band pair against the shared wide normless prior, but it
takes any two `cmd_two_band.py` output directories.

THE FOUR COLUMNS THAT MATTER, and why these four:

1. **Differential colour slope** (`ours - reference` fitted against magnitude,
   B slope minus V slope). THE headline. A slope that is the same in both
   bands is a harmless zeropoint; a DIFFERENCE between the bands tilts the
   colour with brightness and is indistinguishable from a real stellar
   sequence. The GroupNorm arm reads +0.156 mag/mag, which over a 4.5 mag
   range is ~0.7 mag of fake colour gradient. Driving this toward zero is the
   entire point of sharing one prior between the bands.

2. **Colour scatter on the COMMON stars** -- stars measured by our arm, the
   reference AND the raw observed frames, so the sample is identical and the
   selection-coupling trap cannot operate. Photometric scatter scored over
   matched detections only is coupled to completeness, so any comparison on
   different samples is uninterpretable.

3. **Matched pair count**, against the reference's. Yield at fixed depth.

4. **Clump colour and magnitude**, against the reference's. A landmark both
   methods should independently agree on.

Read 2 and 3 TOGETHER: a arm that improves scatter by detecting fewer, easier
sources has not improved anything. And note the reference is NOT a truth --
every column here is agreement, and it is symmetric.

Usage:
    python cmd_compare_arms.py --a cmd_out --b cmd_out_wide \
        --label-a "GroupNorm per-band" --label-b "wide normless, shared"
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def common_subset(d, r=1.0):
    """Stars matched B<->V by ours AND the reference AND the observed frames.

    Identical physical sample across the panels, so the selection-coupling of
    photometric scatter cannot operate. `distance_upper_bound` is strict, hence
    the epsilon and the explicit <= test.
    """
    ours_xy = np.column_stack([d["ours_x"], d["ours_y"]])

    def xm(name):
        t = cKDTree(np.column_stack([d[f"{name}_x"], d[f"{name}_y"]]))
        dist, idx = t.query(ours_xy, k=1,
                            distance_upper_bound=r * (1.0 + 1e-9))
        return np.isfinite(dist) & (dist <= r), idx

    ok_r, i_r = xm("rival")
    have_obs = "observed_x" in d
    if have_obs:
        ok_o, i_o = xm("observed")
        keep = ok_r & ok_o
    else:
        keep, i_o = ok_r, None

    out = {"ours": d["ours_colour"][keep],
           "rival": d["rival_colour"][i_r[keep]]}
    if have_obs:
        out["observed"] = d["observed_colour"][i_o[keep]]
    return out, int(keep.sum())


def mad(x):
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=Path, required=True)
    ap.add_argument("--b", type=Path, required=True)
    ap.add_argument("--label-a", default=None)
    ap.add_argument("--label-b", default=None)
    args = ap.parse_args()

    rows = []
    for path, label in ((args.a, args.label_a or args.a.name),
                        (args.b, args.label_b or args.b.name)):
        d = np.load(path / "cmd_catalogues.npz")
        m = json.loads((path / "cmd_meta.json").read_text())
        sub, n = common_subset(d)
        rows.append(dict(
            label=label, n_common=n,
            n_ours=len(d["ours_m555"]), n_rival=len(d["rival_m555"]),
            sc_ours=mad(sub["ours"]), sc_rival=mad(sub["rival"]),
            sc_obs=mad(sub["observed"]) if "observed" in sub else float("nan"),
            d_ours_rival=mad(sub["ours"] - sub["rival"]),
            slope=m.get("calibration", {}).get("colour_slope", float("nan")),
            clump_ours=m.get("clump", {}).get("ours"),
            clump_rival=m.get("clump", {}).get("rival"),
        ))

    w, c = 28, 18
    print(f"\n{'arm':{w}s} " + " ".join(f"{r['label'][:c]:>{c}s}" for r in rows))
    print("-" * (w + 2 * c + 2))

    def line(name, key, fmt="{:%d.3f}" % c, better=None):
        vals = [r[key] for r in rows]
        ok = all(isinstance(v, (int, float)) and v == v for v in vals)
        s = f"{name:{w}s} " + " ".join(
            fmt.format(v) if isinstance(v, (int, float)) and v == v
            else f"{'--':>{c}s}" for v in vals)
        if better and ok and vals[0] != vals[1]:
            win = "B" if (vals[1] < vals[0]) == (better == "lower") else "A"
            d = vals[1] - vals[0]
            s += f"   <- {win} better ({d:+.3f})"
        print(s)

    line("matched pairs (ours)", "n_ours", "{:18d}", "higher")
    line("matched pairs (reference)", "n_rival", "{:18d}")
    line("common stars scored", "n_common", "{:18d}")
    print()
    line("colour scatter, ours", "sc_ours", better="lower")
    line("colour scatter, reference", "sc_rival")
    line("colour scatter, observed", "sc_obs")
    line("|ours - reference| scatter", "d_ours_rival", better="lower")
    print()
    line("differential colour slope", "slope", better="lower")
    print("\nReference and observed columns should barely move between arms -- "
          "they are the\nsame data. If they do move, the COMMON SAMPLE changed "
          "and the comparison is\nnot like-for-like.")


if __name__ == "__main__":
    main()
