#!/usr/bin/env python3
"""One three-panel PNG per ef patch: ef input | l160 | ADMM diffusion recon.

WHY THIS AND NOT compare_ef_all. That script draws the whole 512^2 region (or
one hand-picked zoom) with one column per ARM, which answers "which solver
setting wins". This answers a different question -- "what does the
reconstruction look like on THIS piece of sky" -- so there is exactly one recon
column and one file per cutout, drawn large enough that a star is a shape and
not four screen pixels.

Cutouts are tiled off the MOSAIC at --size, which need not equal the dataset's
own 64-px patch: the mosaic is contiguous (stride == patch), so --size 128 is
exactly 2x2 dataset patches with nothing invented at the seams -- and 128 is
the size the wide model was trained at.

THE RENDERING IS DELIBERATELY IDENTICAL TO compare_ef_all's, because that is
the figure these panels are meant to match:

  1. the recon mosaic is affine-fitted to l160, min_{g,s} ||g*rec + s - l160||,
     fitted ONCE on the whole mosaic so all patches share one calibration.
     Each checkpoint's flux domain is arbitrary (its own dataset_norm), so an
     unfitted comparison would show calibration, not structure. The fitted g is
     printed and stamped on the figure -- a g far from 1 is the network's scale
     error, and it is information, not a nuisance.
  2. every panel then has its OWN sigma-clipped background removed. The arms
     produce structurally different backgrounds -- a sparse point-source model a
     flat floor, l160 a textured one -- and no single affine map reconciles
     those, so the least-squares fit gets set by the bright pixels and the
     backgrounds land at different levels. Subtracting shows SOURCES on a
     common scale. (This also absorbs the run's --sky pedestal, which is why no
     sky constant is hardcoded here; cf. ef_zoom_patches.py, which subtracts it
     explicitly instead.)
  3. asinh with beta = 0.08 * p99.8(l160 mosaic), one stretch for EVERY patch
     and every panel. A per-patch stretch would make an empty patch look as
     busy as a crowded one; a per-panel stretch would let the width choice
     decide which arm looks noisy.

l160 IS NOT A TRUTH. It is another group's deconvolution of the same real
frame, so "closer to l160" is not "more correct" -- the column is there for
scale and morphology, and the per-patch numbers printed alongside are
agreement, not accuracy.

Run:
    python ef_patch_panels.py --run ef_W_mysettings --out ef_out/panels_W_wide
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.stats import sigma_clipped_stats

import compare_ef_all as C
from red_pnp_deconvolve import TorchNorm

ML = Path("/home/alex/noir_ml/global/ml-decon")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="ef_W_mysettings",
                    help="ADMM output directory holding val_recon.npy")
    ap.add_argument("--data", default="m32_ef_v2_f555w")
    ap.add_argument("--label", default="ADMM diffusion recon",
                    help="title of the single reconstruction panel")
    ap.add_argument("--out", default="ef_out/panels_W_wide")
    ap.add_argument("--stretch", choices=["asinh", "linear"], default="asinh")
    ap.add_argument("--size", type=int, default=128,
                    help="cutout side in px. The dataset's own patch is 64, "
                         "but the mosaic is contiguous so any tiling works; "
                         "128 is the size the wide model was TRAINED at and "
                         "shows enough field to judge crowding. Going much "
                         "past 128 defeats the purpose -- at a fixed panel "
                         "width a star shrinks back to a couple of screen "
                         "pixels, which is what compare_ef_all's whole-mosaic "
                         "panel already does.")
    ap.add_argument("--patches", default="all",
                    help="'all', 'top:N' (N brightest by l160 peak), or an "
                         "explicit list/range like 0,5,9:13")
    ap.add_argument("--no-sub-background", action="store_true",
                    help="skip step 2 above; the panels then differ by a "
                         "constant per arm and the sparse one looks darker")
    ap.add_argument("--dpi", type=int, default=150)
    a = ap.parse_args()

    dd = ML / "data" / a.data
    meta = json.loads((dd / "meta.json").read_text())
    norm = json.loads((dd / "norm.json").read_text())
    obs_p = TorchNorm(norm["observed"]).inverse(
        torch.from_numpy(np.load(dd / "val_observed.npy")).double()).numpy()[:, 0]
    ref_p = TorchNorm(norm["ideal"]).inverse(
        torch.from_numpy(np.load(dd / "val_ideal.npy")).double()).numpy()[:, 0]
    rec_p = np.load(Path(a.run) / "val_recon.npy")[:, 0].astype(np.float64)
    cfg = json.loads((Path(a.run) / "config.json").read_text())

    ef_m, ref_m, rec_m = (C.mosaic(p, meta) for p in (obs_p, ref_p, rec_p))
    rec_m, gain = C.affine_to(rec_m, ref_m)   # fitted once, on the mosaic

    panels = [("ef (input)", ef_m), ("l160 (rival)", ref_m),
              (f"{a.label}\n×{gain:.3g} → l160", rec_m)]
    if not a.no_sub_background:
        panels = [(l, m - sigma_clipped_stats(m, sigma=3.0, maxiters=5)[1])
                  for l, m in panels]

    hi = np.percentile(panels[1][1], 99.8)    # one stretch for every figure
    beta = 0.08 * hi

    def show(ax, im):
        if a.stretch == "linear":
            ax.imshow(im, cmap="magma", vmin=0, vmax=hi, interpolation="nearest")
        else:
            ax.imshow(np.arcsinh(np.clip(im, 0, None) / beta), cmap="magma",
                      vmin=0, vmax=np.arcsinh(hi / beta), interpolation="nearest")

    # Tiles are cut from the MOSAIC, not read off meta["corners"], so --size
    # is free to differ from the dataset's own patch size. The mosaic is
    # contiguous (stride == patch), so a 128-px tile is exactly 2x2 dataset
    # patches and no pixel is invented or duplicated.
    P = a.size
    H, W = ref_m.shape
    y0, _, x0, _ = meta["region"]
    corners = [(y, x) for y in range(0, H - P + 1, P)
               for x in range(0, W - P + 1, P)]
    n_patch = len(corners)
    if not corners:
        raise SystemExit(f"--size {P} exceeds the {H}x{W} mosaic")

    if a.patches == "all":
        idx = list(range(n_patch))
    elif a.patches.startswith("top:"):
        n = int(a.patches.split(":", 1)[1])
        peak = [panels[1][1][y:y + P, x:x + P].max() for y, x in corners]
        idx = list(np.argsort(peak)[::-1][:n])
    else:
        idx = []
        for tok in a.patches.split(","):
            if ":" in tok:
                s, e = tok.split(":")
                idx += list(range(int(s), int(e)))
            else:
                idx.append(int(tok))

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for k in idx:
        yy, xx = corners[k]
        sl = np.s_[yy:yy + P, xx:xx + P]
        # panel width tracks the cutout so a source keeps roughly the same
        # on-screen size as --size grows
        w = 3.6 * max(1.0, P / 64) ** 0.5
        fig, axes = plt.subplots(1, 3, figsize=(w * 3, w + 0.6))
        for ax, (lab, m) in zip(axes, panels):
            show(ax, m[sl])
            ax.set_title(lab, fontsize=9, pad=6)
            ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(f"M32 ef frame — patch {k:02d}  (y {yy + y0}, x {xx + x0}, "
                     f"{P}×{P})  vs l160  ({a.stretch}, recon affine-fitted to "
                     f"l160" + ("" if a.no_sub_background
                                else ", background subtracted") + ")",
                     fontsize=10, y=0.995)
        fig.tight_layout(rect=[0, 0, 1, 0.90])
        f = out / f"patch_{k:02d}.png"
        fig.savefig(f, dpi=a.dpi); plt.close(fig)
        rows.append(dict(patch=k, y=yy + y0, x=xx + x0,
                         l160_peak=float(panels[1][1][sl].max()),
                         recon_peak=float(panels[2][1][sl].max()),
                         ef_peak=float(panels[0][1][sl].max())))

    (out / "index.csv").write_text(
        "patch,y,x,ef_peak,l160_peak,recon_peak\n" +
        "".join(f"{r['patch']},{r['y']},{r['x']},{r['ef_peak']:.1f},"
                f"{r['l160_peak']:.1f},{r['recon_peak']:.1f}\n" for r in rows))
    print(f"  run       {a.run}  (ckpt {Path(cfg['ckpt']).parent.name}, "
          f"sky {cfg['sky']}, {cfg['iters']} iters)")
    print(f"  fitted gain → l160: {gain:.4g}   asinh beta {beta:.3g}")
    print(f"  wrote {len(rows)} PNGs + index.csv to {out}")
    print("  brightest patches by l160 peak: " +
          ", ".join(str(r["patch"]) for r in
                    sorted(rows, key=lambda r: -r["l160_peak"])[:8]))


if __name__ == "__main__":
    main()
