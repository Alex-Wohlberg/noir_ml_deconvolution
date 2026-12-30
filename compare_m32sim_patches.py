#!/usr/bin/env python3
"""Side-by-side patch panels for the m32-sim arms.

Same discipline as compare_m31bK50_patches.py: ONE asinh stretch per row, fixed
from the TRUTH, so columns are comparable by eye. Each run's own patches.png
rescales per panel, which makes a flux-deficient reconstruction look identical
to a correct one.

The m32 truth is a CATALOGUE RENDERING -- 94.50% exact zeros, no diffuse
component -- so the background of each panel is the informative part here, not
just the sources. That is the column where the sky-aug arm (W) would separate
from the no-aug arm (N) if augmentation did anything on this field.
"""
import argparse
import json
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = "/home/alex/noir_ml/global/ml-decon/data/m32_sim_f555w_p128"
ARMS = [
    ("base\n0.46M, 64px-trained", "admm_m32sim_base"),
    ("S\n0.46M, 128px", "admm_m32sim_S"),
    ("N\n4.23M wide, no aug", "admm_m32sim_N"),
    ("W\n4.23M wide, sky-aug", "admm_m32sim_W"),
]


def decode(z, p):
    return p["beta"] * np.sinh(z * (p["hi_s"] - p["lo_s"]) + p["lo_s"]) + p["median"]


def main(RUNS, rows=tuple(range(4)), out="m32sim_arms_4patch.png"):
    norm = json.load(open(f"{DATA}/norm.json"))
    obs = decode(np.load(f"{DATA}/val_observed.npy")[:4, 0].astype(np.float64),
                 norm["observed"])
    truth = decode(np.load(f"{DATA}/val_ideal.npy")[:4, 0].astype(np.float64),
                   norm["ideal"])
    recons = []
    for lab, d in RUNS:
        try:
            recons.append((lab, np.load(f"{d}/val_recon.npy")[:, 0]))
        except FileNotFoundError:
            print(f"skip {d}: no val_recon.npy yet")

    cols = [("observed", obs), ("truth (ideal)", truth)] + recons
    fig, ax = plt.subplots(len(rows), len(cols),
                           figsize=(2.35 * len(cols), 2.45 * len(rows)))
    ax = np.atleast_2d(ax)

    for r, idx in enumerate(rows):
        t = truth[idx]
        # beta MUST come from the FAINT end or the "asinh" stretch is linear.
        # This truth is 94.5% exact zeros, so a percentile over ALL pixels lands
        # up among the bright stars: p99 of |t| is 3867, at which the median
        # star maps to arcsinh(0.25) -- the linear regime, and the whole 6000:1
        # range is invisible. p10 of the NONZERO pixels is 229, which puts the
        # median star at arcsinh(4.2)=2.15 and the brightest at 8.16, i.e. six
        # e-folds of real log compression with the faint end still resolved.
        nz = t[t > 0]
        beta = max(np.percentile(nz, 10) if nz.size else 1.0, 1e-6)
        vmax = np.arcsinh(t.max() / beta)
        show = lambda a: np.arcsinh(np.clip(a, 0, None) / beta)
        for c, (lab, stack) in enumerate(cols):
            a = ax[r, c]
            a.imshow(show(stack[idx]), vmin=0, vmax=vmax, cmap="magma",
                     interpolation="nearest")
            a.set_xticks([]); a.set_yticks([])
            if r == 0:
                a.set_title(lab, fontsize=8)
            if c == 0:
                a.set_ylabel(f"val patch {idx}", fontsize=8)
            if c >= 2:
                f = stack[idx].sum() / t.sum()
                z = 100.0 * (stack[idx] <= 0).mean()
                a.text(0.03, 0.03, f"flux {f:.2f}  zero {z:.1f}%",
                       transform=a.transAxes, fontsize=6.5, color="w")
            elif c == 1:
                z = 100.0 * (t <= 0).mean()
                a.text(0.03, 0.03, f"zero {z:.1f}%", transform=a.transAxes,
                       fontsize=6.5, color="w")

    fig.suptitle(TITLE, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=140)
    print(f"wrote {out}")


TITLE = ("m32 sim F555W val patches (128 px) — identical asinh stretch "
         "per row, set from the truth")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="nocut",
                    choices=["nocut", "dchi4", "cutcompare"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    if a.mode == "nocut":
        runs = ARMS
        out = a.out or "m32sim_arms_4patch.png"
    elif a.mode == "dchi4":
        runs = [(f"{lab}\n+min-dchi2 4", f"{d}_dchi4") for lab, d in ARMS]
        out = a.out or "m32sim_arms_dchi4_4patch.png"
        TITLE += "  |  significance cut --min-dchi2 4"
    else:
        # The pairwise view: the cut's effect on ONE arm, which is the only way
        # to see what it removes rather than just that the background got darker.
        runs = [("W  no cut", "admm_m32sim_W"),
                ("W  +min-dchi2 4", "admm_m32sim_W_dchi4"),
                ("base  no cut", "admm_m32sim_base"),
                ("base  +min-dchi2 4", "admm_m32sim_base_dchi4")]
        out = a.out or "m32sim_cut_compare_4patch.png"
        TITLE += "  |  effect of the significance cut"
    main(runs, out=out)
