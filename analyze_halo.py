"""Measure the bright-source halo in one or more finished runs.

The complaint "bright sources look smoothed" is three separable numbers, and
they move independently -- a change can halve one while inflating another:

  peak/truth    is flux missing from the source core?
  annulus       how much sits in the 1-3px ring around the core, in truth units
  ann/bg        that ring against the SAME image's background far from any
                source. Truth sits at ~1.15. This is the number that says
                "localized halo" rather than "globally inflated noise floor",
                which are different faults with different fixes.

    python analyze_halo.py ablate_avglast/*/ --label-from-dir
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation

DATA = Path("/home/alex/noir_ml/global/ml-decon/data/m31bK50")
INDICES = [88, 113, 531, 648, 972, 1038, 1187, 1308]


def truth_patches(indices, data=DATA):
    """Denormalized ideal patches, same inverse the solver applies."""
    n = json.loads((Path(data) / "norm.json").read_text())["ideal"]
    assert n["method"] == "asinh", n["method"]
    z = np.load(Path(data) / "val_ideal.npy",
                mmap_mode="r")[indices, 0].astype(np.float64)
    return n["median"] + n["beta"] * np.sinh(z * (n["hi_s"] - n["lo_s"]) + n["lo_s"])


def measure(arr, truth):
    """Per-run means over the patch set."""
    yy, xx = np.ogrid[:truth.shape[1], :truth.shape[2]]
    peak, ann, bg, flux = [], [], [], []
    for i in range(len(truth)):
        t = truth[i]
        cy, cx = np.unravel_index(np.argmax(t), t.shape)
        r = np.hypot(yy - cy, xx - cx)
        ring = (r >= 1) & (r <= 3)
        # "background" excludes EVERY source in the truth, not just the
        # brightest, or the halo of a neighbour leaks into it.
        src = binary_dilation(t > np.percentile(t, 99.5), np.ones((7, 7), bool))
        peak.append(arr[i][cy, cx] / t[cy, cx])
        ann.append(arr[i][ring].mean())
        bg.append(arr[i][~src].mean())
        flux.append(arr[i].sum() / t.sum())
    return (np.mean(flux), np.mean(peak), np.mean(ann),
            np.mean(ann) / max(np.mean(bg), 1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path,
                    help="run directories containing val_recon.npy")
    ap.add_argument("--indices", default=",".join(map(str, INDICES)),
                    help="val indices the runs were solved on")
    ap.add_argument("--data-dir", default=str(DATA),
                    help="dataset the runs were solved against (its val_ideal "
                         "and norm.json supply the truth)")
    args = ap.parse_args()

    indices = [int(i) for i in args.indices.split(",")]
    truth = truth_patches(indices, args.data_dir)

    print(f"{'run':24s}{'flux/truth':>12s}{'peak/truth':>12s}"
          f"{'annulus r=1-3':>15s}{'ann/bg':>10s}")
    tf, tp, ta, tr = measure(truth, truth)
    for d in args.runs:
        f = d / "val_recon.npy"
        if not f.exists():
            print(f"{d.name:24s}  (no val_recon.npy -- skipped)")
            continue
        arr = np.load(f)[:, 0]
        if arr.shape[0] != len(truth):
            print(f"{d.name:24s}  ({arr.shape[0]} patches, expected "
                  f"{len(truth)} -- skipped)")
            continue
        fl, pk, an, rt = measure(arr, truth)
        print(f"{d.name:24s}{fl:12.3f}{pk:12.3f}{an:15.4f}{rt:10.2f}")
    print(f"{'truth':24s}{tf:12.3f}{tp:12.3f}{ta:15.4f}{tr:10.2f}")


if __name__ == "__main__":
    main()
