"""Patch comparison across the four f555 ADMM arms.

Two figures, because the headline result is a BACKGROUND property and an asinh
stretch is not the right instrument for it:

  compare_patches.png  the usual asinh panels, one row per patch. Uses
                       row_norm() over {truth, recons} with the OBSERVED panel
                       given its own stretch -- see row_norm's docstring: a
                       per-panel stretch draws the truth with a up-to-20x
                       larger linear width and makes every solver look fuzzy,
                       and shared_norm(truth) degenerates to a black/white step
                       because the m32 truth background is exactly zero.

  compare_floor.png    the actual finding. Black = pixel is EXACTLY zero.
                       zero% 22.8 (groupnorm) vs 78.7 (skyaug_v2) against the
                       truth's 94.8 is a 3.5x difference that the asinh panels
                       genuinely cannot show, because asinh maps 0 and 1e-6 to
                       almost the same grey.

Patches are chosen to span the sparse->dense range rather than taken from the
head of the array: the floor effect is only visible where the truth actually
has a flat background to compare against.
"""
import json
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm

from red_pnp_deconvolve import TorchNorm, row_norm, show, sig_std

DATA = Path("/home/alex/noir_ml/global/ml-decon/data/m32_sim_f555w")
OUT = Path("admm_f555_skyaug")
IDX = [0, 31, 62, 93, 124, 155, 186, 217, 248, 279, 310, 341, 372, 403, 434, 465]
ARMS = ["groupnorm", "normless", "skyaug_v1", "skyaug_v2"]
LABEL = {"groupnorm": "GroupNorm", "normless": "normless",
         "skyaug_v1": "normless\n+skyaug v1 (no-op)",
         "skyaug_v2": "normless\n+skyaug v2"}

n = json.loads((DATA / "norm.json").read_text())
obs = TorchNorm(n["observed"]).inverse(
    torch.from_numpy(np.load(DATA / "val_observed.npy")[IDX]).double()).numpy()[:, 0]
truth = TorchNorm(n["ideal"]).inverse(
    torch.from_numpy(np.load(DATA / "val_ideal.npy")[IDX]).double()).numpy()[:, 0]
rec = {a: np.load(OUT / a / "val_recon.npy")[:, 0] for a in ARMS}

# Span the density range: the floor effect needs a flat truth background to be
# visible at all, and the dense patches are where a floor cut can destroy real
# faint structure. Show both regimes.
nsrc = np.array([(truth[k] > 0).sum() for k in range(len(IDX))])
order = np.argsort(nsrc)
rows = [int(order[0]), int(order[len(order) // 3]),
        int(order[2 * len(order) // 3]), int(order[-1])]

# ---------------------------------------------------------------- figure 1
cols = ["observed"] + ["truth"] + ARMS
fig, axes = plt.subplots(len(rows), len(cols),
                         figsize=(2.05 * len(cols), 2.25 * len(rows)))
for r, k in enumerate(rows):
    panels = [truth[k]] + [rec[a][k] for a in ARMS]
    rn = row_norm(panels)                      # observed EXCLUDED on purpose
    on = AsinhNorm(linear_width=max(sig_std(obs[k]), 1e-30),
                   vmin=float(obs[k].min()), vmax=float(obs[k].max()))
    show(axes[r, 0], obs[k], "observed" if r == 0 else "", norm=on)
    show(axes[r, 1], truth[k], "truth" if r == 0 else "", norm=rn)
    for c, a in enumerate(ARMS):
        show(axes[r, c + 2], rec[a][k], LABEL[a] if r == 0 else "", norm=rn)
    axes[r, 0].set_ylabel(f"idx {IDX[k]}\n{nsrc[k]} src px", fontsize=7)
    axes[r, 0].axis("on")
    axes[r, 0].set_xticks([]); axes[r, 0].set_yticks([])
fig.suptitle("m32_sim_f555w — one asinh stretch per row (row_norm over "
             "truth+recons; observed has its own)", fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.97))
fig.savefig("compare_patches.png", dpi=130)
print("wrote compare_patches.png")

# ---------------------------------------------------------------- figure 2
fig, axes = plt.subplots(len(rows), len(ARMS) + 1,
                         figsize=(2.05 * (len(ARMS) + 1), 2.25 * len(rows)))
for r, k in enumerate(rows):
    for c, (name, img) in enumerate([("truth", truth[k])]
                                    + [(LABEL[a], rec[a][k]) for a in ARMS]):
        z = (img == 0)
        axes[r, c].imshow(z, origin="lower", cmap="gray_r",
                          vmin=0, vmax=1, interpolation="nearest")
        axes[r, c].set_title(f"{name}\n{100 * z.mean():.1f}% zero"
                             if r == 0 else f"{100 * z.mean():.1f}% zero",
                             fontsize=8)
        axes[r, c].axis("off")
    axes[r, 0].set_ylabel(f"idx {IDX[k]}", fontsize=7)
fig.suptitle("Exactly-zero pixels (black = zero). This is the zero% column; "
             "asinh panels cannot show it.", fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.97))
fig.savefig("compare_floor.png", dpi=130)
print("wrote compare_floor.png")

# ---------------------------------------------------------------- numbers
print(f"\n{'patch':>8}{'src px':>8}" + "".join(f"{LABEL[a].splitlines()[0]:>12}"
                                               for a in ARMS))
for k in rows:
    print(f"{IDX[k]:>8}{nsrc[k]:>8}"
          + "".join(f"{100 * (rec[a][k] == 0).mean():>11.1f}%" for a in ARMS))
print(f"{'truth':>8}{'':>8}" + "".join(
    f"{100 * (truth[k] == 0).mean():>11.1f}%" for k in rows[:1]) + "  (first row)")
