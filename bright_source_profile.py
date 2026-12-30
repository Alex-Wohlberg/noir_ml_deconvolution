"""
bright_source_profile.py

Per-source radial diagnostic, binned by TRUTH brightness. Answers "is this
solver blurring the bright sources?" with a number instead of an impression.

For every truth source it reports, as a fraction of that source's own truth
peak:

    core    the reconstruction at the source pixel        -> 1.0 if exact
    r1      mean of the 8 pixels at radius 1              -> 0 if a clean delta
    r2_3    mean of the annulus at radius 2-3             -> the halo/ring term
    shift   distance from the truth pixel to the recon's
            local maximum within 2 px                     -> centroid error

Blurring has a SIGNATURE, and it is not just a low core: flux leaves the
centre and arrives in r1/r2_3, so core falls AND the annuli rise together. A
low core with flat annuli is not blur, it is amplitude loss (the flux went
nowhere near the source). Reporting them side by side is what separates the
two, and they have different fixes.

Only ISOLATED sources are used by default (--isolation 4 px to the nearest
other truth source). On these confusion-limited patches roughly half the
catalogue is blended, and a blended pair inflates r1 for every solver
including a perfect one, which would manufacture the exact artifact this
script is meant to detect.

    python bright_source_profile.py sweep_admm/ds4_eta1 dps_m32/z1.0_eta1 \
        l1_m32_long/fista_tau0.0001
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from red_pnp_deconvolve import TorchNorm, parse_indices
import solver_metrics as sm

DATA = "/home/alex/noir_ml/global/ml-decon/data/m32_klong_nosky"
IDX = "94,282,470,658,846,1034,1222,1410"


def sources(truth, isolation, edge):
    """(patch, y, x, peak) for every isolated truth source."""
    out = []
    for k in range(truth.shape[0]):
        pk = sm.find_peaks(truth[k:k + 1])
        pts = [(y, x) for (_, y, x) in
               [(0, p[1], p[2]) if len(p) == 3 else (0, p[0], p[1])
                for p in pk]]
        H, W = truth[k].shape
        pts = [(y, x) for y, x in pts
               if edge <= y < H - edge and edge <= x < W - edge]
        for y, x in pts:
            d = [np.hypot(y - y2, x - x2) for y2, x2 in pts if (y2, x2) != (y, x)]
            if d and min(d) < isolation:
                continue
            out.append((k, y, x, float(truth[k][y, x])))
    return out


def profile(img, k, y, x, peak):
    a = img[k]
    yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]]
    r = np.hypot(yy - y, xx - x)
    core = a[y, x] / peak
    r1 = a[(r >= 0.9) & (r < 1.5)].mean() / peak
    r23 = a[(r >= 1.5) & (r < 3.5)].mean() / peak
    win = a[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3]
    my, mx = np.unravel_index(int(np.argmax(win)), win.shape)
    shift = float(np.hypot(my - min(y, 2), mx - min(x, 2)))
    return core, r1, r23, shift


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--data-dir", default=DATA)
    ap.add_argument("--indices", default=IDX)
    ap.add_argument("--split", default="val")
    ap.add_argument("--isolation", type=float, default=4.0)
    ap.add_argument("--edge", type=int, default=4)
    ap.add_argument("--bins", type=int, default=4)
    args = ap.parse_args()

    D = Path(args.data_dir)
    n = json.loads((D / "norm.json").read_text())
    idx = parse_indices(args.indices, 10 ** 9)
    truth = TorchNorm(n["ideal"]).inverse(
        torch.from_numpy(np.load(D / f"{args.split}_ideal.npy")[idx]).double()
    ).numpy()[:, 0]

    src = sources(truth, args.isolation, args.edge)
    peaks = np.array([s[3] for s in src])
    order = np.argsort(peaks)
    groups = np.array_split(order, args.bins)
    print(f"[src] {len(src)} isolated truth sources "
          f"(>= {args.isolation:g} px from any neighbour), {args.bins} "
          f"brightness bins\n")

    runs = [("truth", truth)]
    for d in args.dirs:
        f = d / f"{args.split}_recon.npy"
        if not f.exists():
            print(f"[skip] {d}")
            continue
        x = np.load(f)
        runs.append((f"{d.parent.name}/{d.name}", x[:, 0] if x.ndim == 4 else x))

    w = max(max(len(r[0]) for r in runs), 20)
    for gi, g in enumerate(groups):
        lo, hi = peaks[g].min(), peaks[g].max()
        print(f"--- bin {gi + 1}/{args.bins}: truth peak {lo:.3f} - {hi:.3f} "
              f"({len(g)} sources) ---")
        print(f"{'run':<{w}}{'core':>8}{'r1':>8}{'r2_3':>8}{'shift':>8}")
        for name, img in runs:
            p = np.array([profile(img, *src[i][:3], src[i][3]) for i in g])
            m = p.mean(axis=0)
            print(f"{name:<{w}}{m[0]:>8.3f}{m[1]:>8.4f}{m[2]:>8.4f}{m[3]:>8.2f}")
        print()


if __name__ == "__main__":
    main()
