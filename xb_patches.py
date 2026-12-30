"""
xb_patches.py

Real-frame patches side by side: observed, previous model, cross, rival, in both
filters. 64x64 px cut-outs, one brightness stretch per row set (same for every
reconstruction). Patches are picked by rule, not by eye: the tile with the
median number of rival stars, the 95th-percentile tile, and the brightest star
that cross dims in every run.
"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from scipy.ndimage import maximum_filter, uniform_filter
import ast_score as A, ast_diagnose as G, xb_score as X
from rl_rival import FILES, rd
OUT = A.R/"analysis/cmd_out_xb"; NAME = {"f435w": "F435W (blue)", "f555w": "F555W (green-yellow)"}
I = {}
for b in A.BANDS:
    for m in ("old", "cross", "rival"):
        if m != "rival": G.BASE, G.RUNS = str(A.R/X.ARMS[m]), [""]
        I[m, b], C, a, P = G.tiles("rival" if m == "rival" else "ours", "", b)
    f = rd(FILES[b][0]); o = np.stack([f[i:i+128, j:j+128] for i, j in C]); I["obs", b] = o-np.array([A.sky_stats(t)[0] for t in o])[:, None, None]
r = I["rival", "f555w"]; bx = 9*uniform_filter(r, (0, 3, 3)); e = np.zeros((128, 128), bool); e[4:-4, 4:-4] = True
n = ((r >= maximum_filter(r, (0, 3, 3))) & e & (bx > np.percentile(bx, 97))).sum((1, 2)); order = np.argsort(n)
big = lambda m: 81*uniform_filter(I[m, "f555w"], (0, 9, 9)); R, Q = big("rival"), big("cross"); e[:] = False; e[32:96, 32:96] = True
pk = np.nonzero((R >= maximum_filter(R, (0, 9, 9))) & e); bad = Q[pk]/R[pk] < .6; k = np.argmax(np.where(bad, R[pk], 0)); star = [p[k] for p in pk]; w = r[star[0], star[1]-4:star[1]+5, star[2]-4:star[2]+5]; dy, dx = np.unravel_index(w.argmax(), w.shape); star[1] += dy-4; star[2] += dx-4
for h in (1, 4, 7, 10, 13):   # does the missing light turn up further out? all dimmed stars, F555W
    g = [[I[m, "f555w"][t, max(y-h, 0):y+h+1, max(x-h, 0):x+h+1].sum() for m in ("cross", "old", "rival")] for t, y, x in zip(*[p[bad & (R[pk] > np.sort(R[pk])[-60])] for p in pk])]; g = np.array(g); print(f"  box {2*h+1:2d} px, {len(g)} dimmed stars: median light / rival, cross {np.median(g[:, 0]/g[:, 2]):.2f}, previous {np.median(g[:, 1]/g[:, 2]):.2f}")
print("dimmed star: tile", star, "cross/rival light", round(float(Q[pk][k]/R[pk][k]), 2))
sets = [("typical", "Typical patch", order[128], 32, 32), ("crowded", "Crowded patch", order[243], 32, 32), ("bright_star", f"Known problem: cross smears this bright star in F555W", star[0], star[1]-32, star[2]-32)]
ink, mute = "#222222", "#6b6b6b"; plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": ink})
for tag, title, t, y, x in sets:
    f, ax = plt.subplots(2, 4, figsize=(13, 7.2), layout="constrained")
    for i, b in enumerate(A.BANDS):
        cut = {m: I[m, b][t, y:y+64, x:x+64] for m in ("obs", "old", "cross", "rival")}; hi = np.percentile(cut["rival"], 99.8); s = np.percentile(cut["rival"], 90)*.5+1e-9
        for j, (m, l) in enumerate((("obs", "Observed (telescope)"), ("old", "Previous model"), ("cross", "New model (cross)"), ("rival", "Rival"))):
            z = cut[m]; top, soft = (np.percentile(z, 99.8), np.percentile(z, 60)*.5+1e-9) if m == "obs" else (hi, s); p = ax[i, j]; p.imshow(np.arcsinh(np.clip(z, 0, None)/abs(soft))/np.arcsinh(top/abs(soft)), cmap="gray", vmin=0, vmax=1, origin="lower", interpolation="nearest"); p.set_xticks([]); p.set_yticks([]); p.spines[:].set_visible(False)
            if i == 0: p.set_title(l, loc="left", fontsize=12, fontweight="bold")
            if tag == "bright_star" and m != "obs": p.add_patch(plt.Circle((32, 32), 5, fill=False, ec="#e34948", lw=1.5))
        ax[i, 0].set_ylabel(NAME[b], fontsize=11, color=ink)
    f.suptitle(f"{title}: real M32 frame, 64 x 64 pixels. The three reconstructions in a row share one brightness stretch.", x=.01, ha="left", fontsize=11, color=mute); f.savefig(OUT/f"patch_{tag}.png", dpi=110); print(tag, "tile", t, "corner", C[t], "rival peaks", n[t])
