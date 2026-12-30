"""Per-patch comparison of the ef reconstructions against l160.

Writes ef_out/patches_norm/:
    patch_NN.png     one row per patch: ef | l160 | GroupNorm | normless |
                     normless+skyaug, for each of the 64 patches
    contact_sheet.png  all 64 patches, one arm per column block
    per_patch.csv    per-patch floor% and agreement, so a patch can be picked
                     out by number rather than by eye

l160 IS A RIVAL DECONVOLUTION, NOT A TRUTH. Panels are affine-fitted
(gain+offset, fitted on the MOSAIC so every patch shares one calibration) to
l160 before display, exactly as compare_ef_all does -- each checkpoint's flux
domain is arbitrary, so an unfitted comparison would only show calibration.

Stretch: row_norm over {l160, recons} per patch, observed given its own. A
per-panel stretch makes the sparse arms look noisy and the dense one clean
purely through the width choice; see row_norm's docstring in
red_pnp_deconvolve.py for the two ways this figure can lie.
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

DATA = Path("/home/alex/noir_ml/global/ml-decon/data/m32_ef_v2_f555w")
OUT = Path("ef_out/patches_norm")
ARMS = [("GroupNorm", "ef_out/v2_f555w"),
        ("normless", "ef_out/v2_f555w_normless"),
        ("normless+skyaug", "ef_out/v2_f555w_skyaug_v2")]

OUT.mkdir(parents=True, exist_ok=True)
n = json.loads((DATA / "norm.json").read_text())
obs = TorchNorm(n["observed"]).inverse(
    torch.from_numpy(np.load(DATA / "val_observed.npy")).double()).numpy()[:, 0]
# ideal is stored linear (0,1) here and IS l160, per the dataset's meta.json
l160 = np.load(DATA / "val_ideal.npy")[:, 0].astype(np.float64)
rec = {k: np.load(Path(d) / "val_recon.npy")[:, 0].astype(np.float64)
       for k, d in ARMS}
B = len(l160)


def clipped_median(a, iters=5, k=3.0):
    v = np.asarray(a, np.float64).ravel().copy()
    for _ in range(iters):
        m, s = np.median(v), np.std(v)
        keep = np.abs(v - m) < k * s
        if keep.sum() in (0, v.size):
            break
        v = v[keep]
    return float(np.median(v))


def affine_to_l160(x):
    """One gain+offset for the whole set, least-squares onto l160.

    THE OFFSET MUST NOT REACH THE DISPLAY. The fitted s is +370..+374 in this
    domain, so it maps every EXACTLY-ZERO pixel to a large positive constant.
    row_norm pins vmin=0, so the 62% of normless's pixels that are exactly zero
    then render as uniform mid-grey instead of black -- i.e. the offset erases
    the precise property these panels exist to show. (This is not hypothetical:
    the first version of this figure did exactly that.)

    So the fit is used for SCALE, and each panel's own sigma-clipped background
    is removed afterwards. The arms sit at 0 already (their background IS zero),
    l160 sits at ~270 because it is a full image carrying M32's diffuse light
    and has no exact zeros at all -- subtracting puts every panel's sky at 0 and
    shows SOURCES on a common scale, which is the only comparison that means
    anything between a catalogue and an image.
    """
    A = np.stack([x.ravel(), np.ones(x.size)], 1)
    g, s = np.linalg.lstsq(A, l160.ravel(), rcond=None)[0]
    return g * x + s, float(g)


fit, gains = {}, {}
for k, _ in ARMS:
    fit[k], gains[k] = affine_to_l160(rec[k])
    fit[k] = fit[k] - clipped_median(fit[k])
l160_disp = l160 - clipped_median(l160)

cols = ["ef (input)", "l160 (rival)"] + [k for k, _ in ARMS]
rows = []
for i in range(B):
    # ONE stretch for the three ARMS ONLY. l160 must NOT be in that pool: it is
    # a full deconvolved image carrying M32's diffuse light (patch-7 background
    # std 161.7) while the arms are point-source catalogues on a near-zero
    # background (std 0.31-0.39). Pooled, the three catalogues outvote the one
    # image 3-to-1, row_norm's median lands on the catalogue scale, and l160 is
    # drawn 420x too hard -- it renders as a black/white step function, not an
    # image. Same failure row_norm's docstring flags for the observed panel,
    # and the first version of this figure had it.
    #
    # So l160 and ef each get their own stretch. CONSEQUENCE, and it is on the
    # figure: brightness is comparable AMONG the three arms and nowhere else.
    # Do not read "l160 is brighter/denser" off these panels.
    rn = row_norm([fit[k][i] for k, _ in ARMS])
    on = AsinhNorm(linear_width=max(sig_std(obs[i]), 1e-30),
                   vmin=float(obs[i].min()), vmax=float(obs[i].max()))
    ln = AsinhNorm(linear_width=max(sig_std(l160_disp[i]), 1e-30),
                   vmin=float(l160_disp[i].min()),
                   vmax=float(np.percentile(l160_disp[i], 99.9)))
    # Two rows: asinh (structure) and the exactly-zero map (the floor). asinh
    # cannot show the second -- it maps 0 and 1e-6 to the same grey -- and the
    # floor is the whole finding, so it gets its own row rather than a caption.
    fig, ax = plt.subplots(2, len(cols), figsize=(2.15 * len(cols), 4.9))
    show(ax[0, 0], obs[i], cols[0], norm=on)
    show(ax[0, 1], l160_disp[i],
         f"{cols[1]}  [own stretch]\n{100*(l160[i]==0).mean():.1f}% zero",
         norm=ln)
    for c, (k, _) in enumerate(ARMS):
        show(ax[0, c + 2], fit[k][i],
             f"{k}  x{gains[k]:.3f}\n{100*(rec[k][i]==0).mean():.1f}% zero",
             norm=rn)
    ax[1, 0].axis("off")
    for c, (label, raw) in enumerate([("l160", l160[i])]
                                     + [(k, rec[k][i]) for k, _ in ARMS]):
        ax[1, c + 1].imshow(raw == 0, origin="lower", cmap="gray_r",
                            vmin=0, vmax=1, interpolation="nearest")
        ax[1, c + 1].set_title(f"zeros: {100*(raw==0).mean():.1f}%", fontsize=8)
        ax[1, c + 1].axis("off")
    fig.suptitle(
        f"ef patch {i:02d}   top: asinh, backgrounds subtracted — the 3 arms "
        f"share one stretch; ef and l160 each have their own, so compare "
        f"brightness ONLY among the arms\n"
        f"bottom: black = exactly zero   "
        f"(l160 is a rival deconvolution, not a truth)", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / f"patch_{i:02d}.png", dpi=120)
    plt.close(fig)
    rows.append([i] + [100 * (rec[k][i] == 0).mean() for k, _ in ARMS]
                + [100 * (l160[i] == 0).mean()])

with open(OUT / "per_patch.csv", "w") as f:
    f.write("patch," + ",".join(k for k, _ in ARMS) + ",l160\n")
    for r in rows:
        f.write(f"{r[0]}," + ",".join(f"{v:.2f}" for v in r[1:]) + "\n")

# contact sheet: 8x8 of each arm, so a whole arm can be judged at once
for label, img in ([("ef", obs), ("l160", l160_disp)]
                   + [(k, fit[k]) for k, _ in ARMS]):
    fig, axes = plt.subplots(8, 8, figsize=(12, 12))
    rn = row_norm([img[i] for i in range(0, B, 7)])
    for i, a in enumerate(axes.ravel()):
        show(a, img[i], "", norm=rn)
    fig.suptitle(f"ef frame, all 64 patches — {label}", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / f"contact_{label.replace('+','_')}.png", dpi=100)
    plt.close(fig)

print(f"wrote {B} patch figures + {len(ARMS)+2} contact sheets to {OUT}/")
print(f"\n{'arm':>18}{'gain->l160':>12}{'mean zero%':>12}")
for k, _ in ARMS:
    print(f"{k:>18}{gains[k]:>12.3f}"
          f"{np.mean([100*(rec[k][i]==0).mean() for i in range(B)]):>12.1f}")
print(f"{'l160':>18}{1.0:>12.3f}"
      f"{np.mean([100*(l160[i]==0).mean() for i in range(B)]):>12.1f}")
