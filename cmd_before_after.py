"""
cmd_before_after.py

Before / after / rival colour-magnitude density for the input-scale fix.
Same bins and colour scale in every panel; our F555W magnitudes are shifted by
one constant per run onto the rival's zero point. Colours are NOT shifted: the
colour offset is the thing being shown.

Usage: python cmd_before_after.py
"""
from concurrent.futures import ProcessPoolExecutor
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from scipy.spatial import cKDTree
from cmd_two_band import cmd_mode
from check_scale_fix_detail import ARMS, load
from check_scale_fix import R
if __name__ == "__main__":
    with ProcessPoolExecutor(2) as ex: A, B = ex.map(load, [ARMS["joint old"], ARMS["joint fixed"]])
    r = B["rival"]; P = []
    for t, c in (("Joint model, before the fix", A["ours"]), ("Joint model, corrected", B["ours"]), ("Rival (l160 / l640)", r)):
        d, j = cKDTree(c["p"]).query(r["p"]); g = (d <= 1.0001) & (r["v"] > 20) & (r["v"] < 21.5)
        zp = np.median(c["v"][j[g]]-r["v"][g]); k = c["k"]; P.append((t, (c["b"]-c["v"])[k], (c["v"]-zp)[k]))
    ink, mute = "#222222", "#6b6b6b"; plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": ink, "axes.labelcolor": ink, "xtick.color": mute, "ytick.color": mute, "axes.edgecolor": "#bbbbbb"})
    cm = LinearSegmentedColormap.from_list("b", ["#ffffff", "#cfe0f7", "#86b3ec", "#2a78d6", "#123f7a", "#06182f"]); xb, yb = np.arange(-.6, 1.4, .04), np.arange(18.8, 23.61, .06)
    H = [np.histogram2d(v, c, [yb, xb])[0] for _, c, v in P]; vm = np.percentile(np.concatenate([h[h > 0] for h in H]), 99.5); ref = cmd_mode(P[2][1], P[2][2])[0]
    f, ax = plt.subplots(1, 3, figsize=(13, 7), sharey=True, layout="constrained")
    for a, (t, c, v), h in zip(ax, P, H):
        im = a.imshow(h, extent=(xb[0], xb[-1], yb[-1], yb[0]), aspect="auto", cmap=cm, vmin=0, vmax=vm, interpolation="nearest"); q = cmd_mode(c, v)[0]
        a.axvline(ref, color="#e34948", lw=1.2, ls=(0, (5, 4))); a.set_title(t, loc="left", fontsize=12, fontweight="bold", pad=24)
        a.text(0, 1.012, f"{len(c):,} stars, red clump at {q:+.2f}" + ("" if t.startswith("Rival") else f" ({q-ref:+.3f} from rival)"), transform=a.transAxes, color=mute, fontsize=10)
        a.set_xlabel("F435W − F555W colour (mag)"); a.spines[["top", "right"]].set_visible(False); print(t, len(c), round(q, 3))
    ax[0].set_ylabel("F555W (catalogue mag, rival's zero point)"); ax[0].text(ref+.03, 19.0, "rival's clump\ncolour", color=mute, fontsize=9, va="top")
    f.colorbar(im, ax=ax, shrink=.5, pad=.01, label="stars per bin", extend="max").outline.set_visible(False)
    o = R/"analysis/cmd_out_ff_joint_sc/cmd_before_after.png"; f.savefig(o, dpi=130); print(o)
