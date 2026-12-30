#!/usr/bin/env python3
"""Zoomed patch cutouts of an ef reconstruction against l160 -- not a mosaic.

WHY NOT THE MOSAIC. compare_ef_all draws the whole 512^2 region in one panel,
where a 64-px star is four pixels on screen and the thing that actually
distinguishes these images -- what a source LOOKS like -- is invisible. This
draws several small windows at full resolution instead.

THE SKY, WHICH IS THE BUG THIS SCRIPT EXISTS TO NOT REPEAT.
The stored `val_ideal.npy` is NOT l160. The dataset was built with
--matched-reference, so it is

    ideal_stored = a*G*l160 + sky_const        (sky_const = 106.573)

and psf*ideal_stored reproduces ef with NO additive sky (0.1395; adding
106.573 again gives 0.2634). Meanwhile the SOLVER reconstructs an x defined by
whatever `--sky` it was given: b = psf*x + sky_run. So x is the reference
MINUS sky_run, and comparing raw x against ideal_stored is off by exactly one
pedestal. That mistake understated flux (0.391 against 0.525) and put a +376
constant into every displayed panel, which reads as a spurious diffuse
background.

So: this script reads `sky` from each run's own config.json and subtracts it
from the reference. No run is special-cased and no constant is hardcoded.

THE STRETCH. asinh with beta from a percentile over ALL pixels is LINEAR on a
sparse field -- on the m32 sim, p99 of |truth| landed among the bright stars
and the median star mapped to arcsinh(0.25). beta is therefore taken from the
FAINT end of the positive pixels, so the faint population is resolved and the
bright end is genuinely compressed.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import compare_ef_all as C
from red_pnp_deconvolve import TorchNorm

ML = Path("/home/alex/noir_ml/global/ml-decon")


def load(run, data_name):
    dd = ML / "data" / data_name
    meta = json.loads((dd / "meta.json").read_text())
    n = json.loads((dd / "norm.json").read_text())
    obs = C.mosaic(TorchNorm(n["observed"]).inverse(
        torch.from_numpy(np.load(dd / "val_observed.npy")).double()).numpy()[:, 0], meta)
    ref = C.mosaic(np.load(dd / "val_ideal.npy")[:, 0].astype(np.float64), meta)
    rec = C.mosaic(np.load(Path(run) / "val_recon.npy")[:, 0].astype(np.float64), meta)
    cfg = json.loads((Path(run) / "config.json").read_text())
    sky = float(cfg.get("sky", 0.0)) if str(cfg.get("sky", "0")) != "auto" else 0.0
    return obs, ref, rec, sky, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, metavar="LABEL=DIR",
                    help="repeatable; 'LABEL=dir' or just 'dir'. Each run's own "
                         "--sky is read from its config.json and removed from "
                         "the reference, so runs solved with DIFFERENT skies "
                         "are still shown in one frame.")
    ap.add_argument("--data", default="m32_ef_v2_f555w")
    ap.add_argument("--stretch", choices=["asinh", "linear"], default="asinh")
    ap.add_argument("--size", type=int, default=64, help="cutout side in px")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    runs = []
    for spec in a.run:
        lab, _, d = spec.rpartition("=")
        d = d or spec
        runs.append((lab or Path(d).name, d))

    # The reference is shown with the FIRST run's sky removed; each recon is
    # shown as solved. Where runs used different skies the difference is a
    # constant, and it is printed per panel rather than silently absorbed.
    obs, ref_raw, _, sky0, meta = load(runs[0][1], a.data)
    ref = ref_raw - sky0
    recs = []
    for lab, d in runs:
        _, _, rec, sky, _ = load(d, a.data)
        recs.append((f"{lab}\nsolved with sky {sky:g}", rec))

    H, W = ref.shape
    S = a.size
    # Four windows spread across the region, chosen by BRIGHTNESS RANK of the
    # reference so the panels are not all empty sky and not all the same star.
    step = S
    tiles = []
    for y in range(0, H - S + 1, step):
        for x in range(0, W - S + 1, step):
            tiles.append((ref[y:y + S, x:x + S].max(), y, x))
    tiles.sort(reverse=True)
    picks = [tiles[0], tiles[len(tiles) // 8], tiles[len(tiles) // 3],
             tiles[len(tiles) // 2]]

    cols = [("ef (input)", obs), (f"l160 (rival) - sky {sky0:g}", ref)] + recs
    fig, ax = plt.subplots(len(picks), len(cols),
                           figsize=(3.1 * len(cols), 3.2 * len(picks)))
    ax = np.atleast_2d(ax)

    for r, (_, y, x) in enumerate(picks):
        sl = np.s_[y:y + S, x:x + S]
        t = ref[sl]
        pos = t[t > 0]
        beta = max(np.percentile(pos, 25) if pos.size else 1.0, 1e-6)
        vmax = t.max()
        for c, (lab, m) in enumerate(cols):
            im = m[sl]
            axc = ax[r, c]
            if a.stretch == "linear":
                axc.imshow(im, cmap="magma", vmin=0, vmax=vmax,
                           interpolation="nearest")
            else:
                axc.imshow(np.arcsinh(np.clip(im, 0, None) / beta), cmap="magma",
                           vmin=0, vmax=np.arcsinh(vmax / beta),
                           interpolation="nearest")
            axc.set_xticks([]); axc.set_yticks([])
            if r == 0:
                axc.set_title(lab, fontsize=9)
            if c == 0:
                axc.set_ylabel(f"y{y} x{x}", fontsize=8)
            axc.text(0.03, 0.03, f"med {np.median(im):.1f}  max {im.max():.0f}",
                     transform=axc.transAxes, fontsize=7, color="w")

    fig.suptitle(f"M32 ef — {S}x{S} cutouts at full resolution ({a.stretch}; "
                 f"one stretch per row from the reference; reference has the "
                 f"run's own sky {sky0:g} removed)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print(f"wrote {a.out}   (sky removed from reference: {sky0:g})")


if __name__ == "__main__":
    main()
