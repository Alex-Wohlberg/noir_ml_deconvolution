#!/usr/bin/env python3
"""Side-by-side patch panels for the m31bK50 arms.

Every panel is drawn with ONE stretch, fixed from the TRUTH of each row, so
columns are comparable by eye. Each run's own patches.png sets its own vmin/vmax
per panel, which makes a flux-deficient reconstruction look identical to a
correct one -- the whole point here is that flux/truth runs 0.69 to 0.99 across
these runs, and that has to be visible.
"""
import json
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = "../global/ml-decon/data/m31bK50"
RUNS = [
    ("fft_best\nold prior, 0.46M/45px", "admm_fft_best"),
    ("C_truematch\nnew prior, 4.24M/85px", "admm_m31bK50_C_truematch"),
]


def decode(z, p):
    return p["beta"] * np.sinh(z * (p["hi_s"] - p["lo_s"]) + p["lo_s"]) + p["median"]


def main(rows=tuple(range(8)), out="m31bK50_C_vs_fft_8patch.png"):
    norm = json.load(open(f"{DATA}/norm.json"))
    obs = decode(np.load(f"{DATA}/val_observed.npy")[:16, 0].astype(np.float64),
                 norm["observed"])
    truth = decode(np.load(f"{DATA}/val_ideal.npy")[:16, 0].astype(np.float64),
                   norm["ideal"])
    recons = [(lab, np.load(f"{d}/val_recon.npy")[:, 0]) for lab, d in RUNS]

    cols = [("observed", obs), ("truth (ideal)", truth)] + recons
    fig, ax = plt.subplots(len(rows), len(cols),
                           figsize=(2.35 * len(cols), 2.45 * len(rows)))
    ax = np.atleast_2d(ax)

    for r, idx in enumerate(rows):
        # One stretch per row, taken from the truth. asinh, so faint structure
        # and the background floor are both visible at a 6000:1 dynamic range.
        t = truth[idx]
        beta = max(np.percentile(np.abs(t), 60), 1e-6)
        vmax = np.arcsinh(np.percentile(t, 99.9) / beta)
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
                a.text(0.03, 0.03, f"flux {f:.2f}  zero {z:.0f}%",
                       transform=a.transAxes, fontsize=6.5, color="w")

    fig.suptitle("m31bK50 val patches — identical asinh stretch per row, "
                 "set from the truth", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=140)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
