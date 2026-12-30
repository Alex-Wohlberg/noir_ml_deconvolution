"""
cmd_fair.py - CMD of ours and the rival's with BOTH measured the same way: colours from a 1.7 px Gaussian window centred on each star.
Lists: patched catalogue (equal-size part) and the rival's list, as before; F555W magnitudes unchanged. Bright stars (flag 1) are measured on solo.
"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np, ast_score as A, ast_diagnose as G
from cmd_two_band import cmd_mode
z = np.load("overnight/product/patched.npz"); t = (z["flag"] & 4) == 0; solo = (z["flag"][t] & 1) > 0; mad = A.mad
def tiles(m, b): G.BASE, G.RUNS = str(A.R/("cmd_xb_solo" if m == "solo" else "cmd_xb_cross")), [""] if m == "solo" else ["", "_s10", "_s11", "_s12"]; return G.tiles("rival" if m == "rival" else "ours", "", b)
def colour(m, p):
    I = {b: tiles(m, b) for b in A.BANDS}; k = {tuple(c): i for i, c in enumerate(I["f555w"][1].tolist())}; out = np.full(len(p), np.nan); g = np.arange(-4, 5)
    for n, (x, y) in enumerate(p.astype(int)):
        i = k[(y//128*128, x//128*128)]; v, u = y % 128, x % 128; Y, X = v+g, u+g; a, b = (Y >= 0) & (Y < 128), (X >= 0) & (X < 128)
        w = np.clip(I["f555w"][0][i, max(v-1, 0):v+2, max(u-1, 0):u+2], 0, None); gy, gx = np.mgrid[max(v-1, 0):min(v+2, 128), max(u-1, 0):min(u+2, 128)]; T = w.sum()+1e-9; K = np.exp(-((Y[a][:, None]-(w*gy).sum()/T)**2+(X[b][None]-(w*gx).sum()/T)**2)/2/1.7**2)
        f = [(K*I[q][0][i][np.ix_(Y[a], X[b])]).sum() for q in A.BANDS]; P = [I[q][3] for q in A.BANDS]
        if min(f) > 0: out[n] = -2.5*np.log10(f[0]/P[0]["exptime"])+P[0]["stmag_zp"]+2.5*np.log10(f[1]/P[1]["exptime"])-P[1]["stmag_zp"]
    return out
p, vo = z["p"][t], z["v"][t]; co = colour("avg4", p); so = colour("solo", p[solo]); br = (vo < 21.5) & (vo > 20); cr = colour("rival", z["rp"]); rv = z["rv"]
co[solo] = so; ref = np.nanmedian((z["rb"]-z["rv"])[(rv > 20) & (rv < 21.5)])
co += ref-np.nanmedian(co[br]); cr += ref-np.nanmedian(cr[(rv > 20) & (rv < 21.5)])            # both windows on the same colour zero point
S = [("Ours", co, vo), ("Rival", cr, rv)]; np.savez("overnight/product/cmd_fair.npz", co=co, vo=vo, cr=cr, rv=rv)
for n, c, v in S: print(n, len(v), "clump %+.3f" % cmd_mode(c[np.isfinite(c)], v[np.isfinite(c)])[0], " spread "+"  ".join(f"{lo}-{hi}: {mad(c[q]):.3f} (n{q.sum()})" for lo, hi in ((19, 22), (20.5, 21.5), (21.5, 22), (22, 22.5), (22.5, 23)) for q in [(v >= lo) & (v < hi) & np.isfinite(c)]))
ink, mute = "#222222", "#6b6b6b"; plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": ink, "axes.labelcolor": ink, "xtick.color": mute, "ytick.color": mute, "axes.edgecolor": "#bbbbbb"})
cm = LinearSegmentedColormap.from_list("b", ["#ffffff", "#cfe0f7", "#86b3ec", "#2a78d6", "#123f7a", "#06182f"]); xb, yb = np.arange(-.6, 1.4, .04), np.arange(18, 23.61, .06); H = [np.histogram2d(v[np.isfinite(c)], c[np.isfinite(c)], [yb, xb])[0] for _, c, v in S]; vm = np.percentile(np.concatenate([h[h > 0] for h in H]), 99.5)
f, ax = plt.subplots(1, 2, figsize=(10, 7.4), sharey=True, layout="constrained")
for k, (a, (n, c, v), h) in enumerate(zip(ax, S, H)):
    q = np.isfinite(c); im = a.imshow(h, extent=(xb[0], xb[-1], yb[-1], yb[0]), aspect="auto", cmap=cm, vmin=0, vmax=vm, interpolation="nearest"); a.set_title(["Ours: four-run average, bright stars patched", "Rival"][k], loc="left", fontsize=12, fontweight="bold", pad=38)
    a.text(0, 1.012, f"red clump at {cmd_mode(c[q], v[q])[0]:+.2f}\ncolour spread (brighter than 22): {mad(c[q & (v < 22)]):.3f}", transform=a.transAxes, color=mute); a.set_xlabel("F435W − F555W colour (mag)"); a.spines[["top", "right"]].set_visible(False)
    if k == 0: a.axhspan(23, yb[-1], color="#777777", alpha=.18, lw=0); a.text(.98, .012, "fainter than 23: our colours are\npartly guessed, do not interpret", transform=a.transAxes, ha="right", va="bottom", fontsize=9)
ax[0].set_ylabel("F555W (catalogue mag, rival's zero point)"); f.suptitle(f"M32, the {len(vo):,} most significant stars from each method, colours of both measured in the same 1.7 px window", x=.01, ha="left", fontsize=11, color=mute)
f.colorbar(im, ax=ax, shrink=.5, pad=.01, label="stars per bin", extend="max").outline.set_visible(False); f.savefig("overnight/product/cmd_fair.png", dpi=130)
