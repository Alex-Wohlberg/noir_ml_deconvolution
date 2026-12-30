"""Translate patch indices between two datasets cut from the same image pair.

gen_data.py assigns patches to train/val by spatial block, so changing
val_fraction reshuffles which blocks land in val AND renumbers everything.
`--indices 0:16` therefore selects *different sky* in two datasets, which makes
any side-by-side comparison indexed by position meaningless.

This maps positions through the (corner_y, corner_x) in each manifest.csv, so
both runs solve the same patches:

    python corner_match.py --ref DIR_A --indices 0:16 --other DIR_B

prints the --indices string to pass to the run on DIR_B.
"""

import argparse
import csv
from pathlib import Path


def corners(data_dir, split):
    """Positional index -> (corner_y, corner_x), in the order gen_data.py saved."""
    rows = csv.DictReader((Path(data_dir) / "manifest.csv").open())
    return [(int(r["corner_y"]), int(r["corner_x"]))
            for r in rows if r["split"] == split]


def parse_indices(spec, count):
    """Same grammar as the solvers: comma-separated ints and start:stop slices."""
    out = []
    for part in spec.split(","):
        part = part.strip()
        if ":" in part:
            start, stop = part.split(":")
            out.extend(range(int(start or 0), int(stop or count)))
        else:
            out.append(int(part))
    return [i for i in out if 0 <= i < count]


def compress(indices):
    """Collapse runs into start:stop so the output stays readable on a CLI."""
    if not indices:
        return ""
    parts, run_start, prev = [], indices[0], indices[0]
    for i in indices[1:] + [None]:
        if i == prev + 1:
            prev = i
            continue
        parts.append(f"{run_start}:{prev + 1}" if prev > run_start else str(run_start))
        run_start = prev = i
    return ",".join(parts)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ref", required=True, help="dataset the --indices refer to")
    p.add_argument("--other", required=True, help="dataset to translate them into")
    p.add_argument("--indices", default="0:16")
    p.add_argument("--split", default="val", choices=["val", "train"])
    p.add_argument("--quiet", action="store_true", help="print only the indices")
    args = p.parse_args()

    ref = corners(args.ref, args.split)
    other = corners(args.other, args.split)
    position = {c: i for i, c in enumerate(other)}

    wanted = parse_indices(args.indices, len(ref))
    matched, missing = [], []
    for i in wanted:
        c = ref[i]
        (matched if c in position else missing).append(c)

    if not args.quiet:
        print(f"[ref  ] {args.ref}: {len(ref)} {args.split} patches")
        print(f"[other] {args.other}: {len(other)} {args.split} patches")
        print(f"[overlap] {len(set(ref) & set(other))} corners in both")
        if missing:
            print(f"[warn] {len(missing)} of {len(wanted)} ref corners are not in "
                  f"{args.split} of --other (likely train there): {missing[:5]}")
        for i, c in zip(wanted, (ref[i] for i in wanted)):
            here = position.get(c)
            print(f"  ref[{i:5d}] = corner {c}"
                  + (f"  ->  other[{here}]" if here is not None else "  ->  ABSENT"))

    print(compress(sorted(position[c] for c in matched)))


if __name__ == "__main__":
    main()
