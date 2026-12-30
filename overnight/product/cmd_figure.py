"""CMD of the patched catalogue beside the rival's, same number of stars, same bins; magnitudes where our colours are partly guessed are greyed out."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from cmd_two_band import cmd_mode
mad = lambda x: 1.4826*np.median(abs(x-np.median(x)))
z = np.load("overnight/product/patched.npz"); t = (z["flag"] & 4) == 0; P = [("Ours: four-run average, bright stars patched", z["b"][t]-z["v"][t], z["v"][t]), ("Rival", z["rb"]-z["rv"], z["rv"])]
ink, mute = "#222222", "#6b6b6b"; plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": ink, "axes.labelcolor": ink, "xtick.color": mute, "ytick.color": mute, "axes.edgecolor": "#bbbbbb"})
cm = LinearSegmentedColormap.from_list("b", ["#ffffff", "#cfe0f7", "#86b3ec", "#2a78d6", "#123f7a", "#06182f"]); xb, yb = np.arange(-.6, 1.4, .04), np.arange(18, 23.61, .06)
H = [np.histogram2d(v, c, [yb, xb])[0] for _, c, v in P]; vm = np.percentile(np.concatenate([h[h > 0] for h in H]), 99.5)
f, ax = plt.subplots(1, 2, figsize=(10, 7.4), sharey=True, layout="constrained")
for k, (a, (n, c, v), h) in enumerate(zip(ax, P, H)):
    im = a.imshow(h, extent=(xb[0], xb[-1], yb[-1], yb[0]), aspect="auto", cmap=cm, vmin=0, vmax=vm, interpolation="nearest"); a.set_title(n, loc="left", fontsize=12, fontweight="bold", pad=38)
    a.text(0, 1.012, f"red clump at {cmd_mode(c, v)[0]:+.2f}\ncolour spread (brighter than 22): {mad(c[v < 22]):.3f}", transform=a.transAxes, color=mute); a.set_xlabel("F435W − F555W colour (mag)"); a.spines[["top", "right"]].set_visible(False)
    if k == 0: a.axhspan(23, yb[-1], color="#777777", alpha=.18, lw=0); a.text(.98, .012, "fainter than 23: our colours are\npartly guessed, do not interpret", transform=a.transAxes, ha="right", va="bottom", fontsize=9, color=ink)
ax[0].set_ylabel("F555W (catalogue mag, rival's zero point)"); f.suptitle(f"M32, the {t.sum():,} most significant stars from each method", x=.01, ha="left", fontsize=11, color=mute)
f.colorbar(im, ax=ax, shrink=.5, pad=.01, label="stars per bin", extend="max").outline.set_visible(False); f.savefig("overnight/product/cmd_patched.png", dpi=130)
