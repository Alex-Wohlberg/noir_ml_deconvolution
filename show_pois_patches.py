"""Side-by-side panels for the Poisson sweep.

Stretch choice matters here and the obvious one is wrong. shared_norm(truth)
degenerates on m32 -- the truth background is EXACTLY zero, so sig_std is 0 and
asinh collapses to a step function (every panel renders pure black/white). But
a per-panel stretch would also be wrong for THIS figure, because the whole
question is whether one method's background floor is higher than another's, and
per-panel normalization hides exactly that.

So: one stretch per ROW, taken from the OBSERVED patch, applied to every column.
The observed frame has a real, non-degenerate background, and holding the
mapping fixed across columns is what makes "is the sky filled in" visible.
"""
import sys, json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/alex/noir_ml/mycode")
from red_pnp_deconvolve import TorchNorm, AsinhNorm, parse_indices, sig_std

D = Path("/home/alex/noir_ml/global/ml-decon/data/m32_klong_nosky")
IDX = "94,282,470,658,846,1034,1222,1410"
n = json.loads((D / "norm.json").read_text())
idx = parse_indices(IDX, 10 ** 9)
b = TorchNorm(n["observed"]).inverse(
    torch.from_numpy(np.load(D / "val_observed.npy")[idx]).double()).numpy()[:, 0]
truth = TorchNorm(n["ideal"]).inverse(
    torch.from_numpy(np.load(D / "val_ideal.npy")[idx]).double()).numpy()[:, 0]

COLS = [("observed", None), ("truth", None),
        ("L2 (z1.0)", "dps_m32/z1.0"),
        ("pois c=100\n(=L2 control)", "dps_m32_pois/c100_control"),
        ("pois c=auto", "dps_m32_pois/auto_z1"),
        ("pois c=0.001", "dps_m32_pois/c0.001_z1"),
        ("ADMM", "sweep_admm/ds4_eta1_rho0.03")]
imgs = {t: (np.load(Path(p) / "val_recon.npy")[:, 0] if p else None)
        for t, p in COLS}
imgs["observed"], imgs["truth"] = b, truth

ROWS = [0, 2, 4, 6]          # 0,2 = faint flat-background; 4,6 = bright crowded
fig, axes = plt.subplots(len(ROWS), len(COLS),
                         figsize=(2.35 * len(COLS), 2.6 * len(ROWS)),
                         squeeze=False)
for r, k in enumerate(ROWS):
    w = max(sig_std(b[k]), 1e-30)
    norm = AsinhNorm(linear_width=w, vmin=0.0,
                     vmax=float(np.percentile(truth[k], 99.95)))
    for c, (title, _) in enumerate(COLS):
        ax = axes[r][c]
        ax.imshow(imgs[title][k], origin="lower", cmap="magma", norm=norm)
        ax.set_xticks([]); ax.set_yticks([])
        if r == 0:
            ax.set_title(title, fontsize=9)
        if c == 0:
            ax.set_ylabel(f"patch {idx[k]}\nsky={np.median(b[k]):.4f}",
                          fontsize=8)
fig.suptitle("m32 val patches -- one asinh stretch per row, from the observed, "
             "held fixed across columns", fontsize=10)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig("dps_m32_pois/patches.png", dpi=135)
print("wrote dps_m32_pois/patches.png")

# ---- the floor, quantitatively: pixel histogram where the TRUTH is zero ----
# One explicit colour per method, shared by both panels. The default cycle
# would assign different colours in each panel, because the two loops skip a
# different number of columns -- which reads as a result and is not one.
CLR = {"observed": "0.55", "L2 (z1.0)": "tab:blue",
       "pois c=100\n(=L2 control)": "tab:cyan", "pois c=auto": "tab:orange",
       "pois c=0.001": "tab:red", "ADMM": "tab:green"}
fig2, axes2 = plt.subplots(1, 2, figsize=(12, 4.2))
zero = truth == 0
for title, _ in COLS:
    if title == "truth":
        continue
    v = imgs[title][zero]
    axes2[0].hist(v, bins=np.linspace(-0.01, 0.06, 200), histtype="step",
                  label=title.replace("\n", " "), lw=1.4, density=True,
                  color=CLR[title])
axes2[0].set_yscale("log")
axes2[0].set_xlabel("pixel value where TRUTH == 0")
axes2[0].set_ylabel("density (log)")
axes2[0].set_title("background floor: truth is exactly 0 on 94.7% of pixels")
axes2[0].legend(fontsize=7)

for title, _ in COLS:
    if title in ("observed", "truth"):
        continue
    v = np.sort(imgs[title][zero])
    axes2[1].plot(np.linspace(0, 100, len(v)), v, lw=1.4, color=CLR[title],
                  label=title.replace("\n", " "))
axes2[1].plot(np.linspace(0, 100, int(zero.sum())),
              np.zeros(int(zero.sum())), "k--", lw=1.2, label="truth (= 0)")
axes2[1].set_ylim(-0.005, 0.05)
axes2[1].set_xlabel("percentile of truth-is-zero pixels")
axes2[1].set_ylabel("recon value")
axes2[1].set_title("same data as a quantile curve -- lower is better")
axes2[1].legend(fontsize=7)
fig2.tight_layout()
fig2.savefig("dps_m32_pois/floor.png", dpi=135)
print("wrote dps_m32_pois/floor.png")

print(f"\n{'method':>26} {'median':>9} {'p90':>9} {'p99':>9}   (truth-is-zero pixels)")
for title, _ in COLS:
    v = imgs[title][zero]
    print(f"{title.replace(chr(10),' '):>26} "
          + " ".join(f"{x:9.5f}" for x in np.percentile(v, [50, 90, 99])))
