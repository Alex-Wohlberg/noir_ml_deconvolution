"""
cmd_averaged.py

CMD of the joint model from one run, from the average of four runs, and the
rival's, all cut to the SAME number of stars (the rival's count at dchi2 >= 100
in both bands; ours ranked by the weaker band). Same bins and colour scale. Our
F555W magnitudes are shifted onto the rival's zero point; colours are not.

Usage: python cmd_averaged.py
"""
from concurrent.futures import ProcessPoolExecutor
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from scipy.spatial import cKDTree
from cmd_two_band import cmd_mode
from check_scale_fix_detail import load, mad
from check_scale_fix import R
if __name__ == "__main__":
    with ProcessPoolExecutor(2) as ex: A, B = ex.map(load, [("cmd_bands_full_joint_sc", "m32_fullj_sc"), ("cmd_bands_full_joint_sc_avg4", "m32_fullj_sc")])
    r = B["rival"]; n = int(r["k"].sum()); P = []
    for t, c in (("Ours, one run", A["ours"]), ("Ours, four runs averaged", B["ours"]), ("Rival (l160 / l640)", r)):
        d, j = cKDTree(c["p"]).query(r["p"]); g = (d <= 1.0001) & (r["v"] > 20) & (r["v"] < 21.5); zp = np.median(c["v"][j[g]]-r["v"][g])
        w = np.where(np.isfinite(c["b"]) & np.isfinite(c["v"]) & (c["b"] < 40), np.minimum(c["db"], c["dv"]), 0); k = np.argsort(-w)[:n]; P.append((t, (c["b"]-c["v"])[k], c["v"][k]-zp)); print(f"{t}: {c['k'].sum()} stars at dchi2>=100; cut to {n}")
    ink, mute = "#222222", "#6b6b6b"; plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": ink, "axes.labelcolor": ink, "xtick.color": mute, "ytick.color": mute, "axes.edgecolor": "#bbbbbb"})
    cm = LinearSegmentedColormap.from_list("b", ["#ffffff", "#cfe0f7", "#86b3ec", "#2a78d6", "#123f7a", "#06182f"]); xb, yb = np.arange(-.6, 1.4, .04), np.arange(18.8, 23.61, .06)
    H = [np.histogram2d(v, c, [yb, xb])[0] for _, c, v in P]; vm = np.percentile(np.concatenate([h[h > 0] for h in H]), 99.5); ref = cmd_mode(P[2][1], P[2][2])[0]
    f, ax = plt.subplots(1, 3, figsize=(13, 7), sharey=True, layout="constrained")
    for a, (t, c, v), h in zip(ax, P, H):
        im = a.imshow(h, extent=(xb[0], xb[-1], yb[-1], yb[0]), aspect="auto", cmap=cm, vmin=0, vmax=vm, interpolation="nearest"); q = cmd_mode(c, v)[0]; s = v < 22
        a.axvline(ref, color="#e34948", lw=1.2, ls=(0, (5, 4))); a.set_title(t, loc="left", fontsize=12, fontweight="bold", pad=38)
        a.text(0, 1.012, f"red clump at {q:+.2f}\ncolour spread (brighter than 22): {mad(c[s]):.3f}", transform=a.transAxes, color=mute, fontsize=10); a.set_xlabel("F435W − F555W colour (mag)"); a.spines[["top", "right"]].set_visible(False)
        print(f"{t}: clump {q:+.3f}; colour spread "+"  ".join(f"{lo}-{hi}: {mad(c[(v>=lo)&(v<hi)]):.3f} (n{((v>=lo)&(v<hi)).sum()})" for lo, hi in ((19, 22), (20.5, 21.5), (21.5, 22), (22, 22.5), (22.5, 23), (23, 23.5)))+f"; 16/50/84% mag {np.percentile(v, [16, 50, 84]).round(2)}")
    ax[0].set_ylabel("F555W (catalogue mag, rival's zero point)"); ax[0].text(ref+.03, 19.0, "rival's clump\ncolour", color=mute, fontsize=9, va="top")
    f.suptitle(f"M32 colour-magnitude diagram, {n:,} most significant stars from each method", x=.01, ha="left", fontsize=11, color=mute)
    f.colorbar(im, ax=ax, shrink=.5, pad=.01, label="stars per bin", extend="max").outline.set_visible(False)
    o = R/"analysis/cmd_out_ff_joint_sc/cmd_averaged.png"; f.savefig(o, dpi=130); print(o)
