"""figure_all.py    pictures and robustness for the all-star map on the REAL planted frames; main comparison: ours + map (rank peak) against the plain rival"""
import sys; from pathlib import Path; D = Path(__file__).resolve().parent; sys.path[:0] = [str(D), str(D.parent)]
import score_all as Z, glob, numpy as np; sys.path.insert(0, "/home/alex/noir_ml/mycode/overnight/retrain"); import score_retrain as R
from scipy.ndimage import uniform_filter; from scipy.spatial import cKDTree
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
S = (1, 2, 3, 4); T = {s: dict(np.load(R.D/f"m32_ast/ast{s}_stars.npz")) for s in S}; A4 = ("cmd_xb_cross", ("", "_s10", "_s11", "_s12")); cat = {(a, s): R.catalogue(x, s) for a, x in (("avg4", A4), ("rival", "rival")) for s in (0, *S)}; zp = {a: R.zeros(cat, a, S, T) for a in ("avg4", "rival")}; zp["map"] = zp["avg4"]
img = {s: R.mosaic(A4, s, R.V) for s in (0, *S)}; Q = np.mean([np.load(f) for f in sorted(glob.glob(str(D/"all/real_28_*.npy")))], 0); p = R.MT[R.V]["photometry"]
for s in (0, *S):
    c = Z.stars(Q[s], R.CO, img[s]); i = np.rint(c[:, :2]).astype(int).clip(0, R.W-1); c = c[R.EDGE[i[:, 1], i[:, 0]]]; m = -2.5*np.log10(c[:, 2]/p["exptime"])+p["stmag_zp"]; cat["map", s] = dict(p=c[:, :2], v=m, b=m, sv=c[:, 4], sb=c[:, 4], f=c[:, 2])
for N in (30471, 48585, 65000): print(f"list of {N}: rival's faintest source is {np.sort(cat['rival', 0]['sv'])[-N]:.1f} sigma, ours (average) {np.sort(cat['avg4', 0]['sv'])[-N]:.1f}, map peak value {np.sort(cat['map', 0]['sv'])[-N]:.3f}; lists run to {len(cat['rival', 0]['sv'])}, {len(cat['avg4', 0]['sv'])}, {len(cat['map', 0]['sv'])}")
al = lambda k: np.concatenate([T[s][k] for s in S]); v, x, y = al("v"), al("x"), al("y"); cell = (y//256).astype(int)*8+(x//256).astype(int); f0 = R.find; ALL = v > 0
def finder(rad, dm):
    def g(c, k, t, z): q = np.flatnonzero(k); d, j = cKDTree(c["p"][q]).query(np.c_[t["x"], t["y"]]); j = q[j]; return np.where((d <= rad) & (abs(c["v"][j]-z-t["v"]) < dm), j, -1)
    return g
for rad, dm in ((1., 1.), (1.5, .5), (1., .5)):
    R.find = finder(rad, dm)
    for N in (30471, 48585, 65000): o = {a: R.score(cat, a, S, T, zp[a], "v", N) for a in ("map", "avg4", "rival")}; print(f"match within {rad} px and {dm} mag, {N}: "+"  ".join(f"{a} {R.comp(o[a], ALL):.1f}" for a in o)+"  | map - rival %+.1f +- %.1f | map - average %+.1f +- %.1f" % (*R.jack(lambda q: R.comp(o["map"], q)-R.comp(o["rival"], q), cell), *R.jack(lambda q: R.comp(o["map"], q)-R.comp(o["avg4"], q), cell)))
R.find = f0; plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}); E = np.r_[21, np.arange(22, 25.1, .5)]; X = (E[1:]+E[:-1])/2
ST = {"map": ("#2a78d6", "o", "-", "Ours, with star map"), "avg4": ("#2a78d6", "o", ":", "Ours, plain average"), "rival": ("#008300", "s", "-", "Lucy-Richardson, plain")}; fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.3), sharey=True)
for a, (N, n) in zip(ax, ((30471, "Strict list: 30,471 sources"), (48585, "5 sigma list: 48,585 sources"), (65000, "Longer list: 65,000 sources"))):
    o = {k: R.score(cat, k, S, T, zp[k], "v", N) for k in ST}
    for k, (c, mk, ls, lb) in ST.items():
        z = np.array([R.jack(lambda q: R.comp(o[k], q & (v >= l) & (v < h)), cell) for l, h in zip(E[:-1], E[1:])]); a.errorbar(X, z[:, 0], z[:, 1], color=c, marker=mk, ls=ls, lw=2, ms=6, mfc="white" if k == "avg4" else c, label=lb)
    a.axhline(50, color="0.75", lw=.8, zorder=0); a.set_title(n, loc="left", fontsize=11); a.set_xlabel("F555W magnitude of the planted star"); a.grid(axis="y", color="0.92"); a.set_axisbelow(True)
ax[0].set_ylabel("Planted stars found (%)"); ax[0].set_ylim(0, 103); ax[0].legend(frameon=False, loc="lower left"); fig.suptitle("Real m32 frames, all 8,100 planted stars", x=.01, ha="left"); fig.tight_layout(); fig.savefig(D/"all/completeness_real.png", dpi=130)
s = 1; rv, n = R.mosaic("rival", s, R.V), 48; pim, pro, ob = np.zeros((R.W, R.W)), np.zeros((R.W, R.W)), np.zeros((R.W, R.W)); c = cat["map", s]; th = np.sort(cat["map", 0]["sv"])[-48585]; k = c["sv"] >= th; i = np.rint(c["p"][k]).astype(int); np.add.at(pim, (i[:, 1], i[:, 0]), c["f"][k]); import train_all as TA
raw = TA.real(s)[:, 1].numpy()
for q, (a, b) in enumerate(R.CO): pro[a:a+128, b:b+128] = Q[s][q, 0]; ob[a:a+128, b:b+128] = np.sinh(raw[q])*TA.OB
sa = R.MT[R.V]["normalization"]["scale_a"]; L = lambda im: np.arcsinh(np.maximum(im, 0)*sa/881.); t = T[s]; ch = [q for q in range(len(t["x"])) if 23 < t["v"][q] < 24 and 30 < t["x"][q] % 128 < 98 and 30 < t["y"][q] % 128 < 98]; ch = [ch[q] for q in np.random.default_rng(3).choice(len(ch), 3, replace=False)]; fig, ax = plt.subplots(3, 5, figsize=(15, 9.6))
for r, q in enumerate(ch):
    a, b = int(t["y"][q])-n//2, int(t["x"][q])-n//2; w = np.s_[a:a+n, b:b+n]; m = (t["x"] > b) & (t["x"] < b+n-1) & (t["y"] > a) & (t["y"] < a+n-1)
    for e, (nm, im, cm, lo, hi) in zip(ax[r], (("Observed", ob, "gray", np.percentile(ob[w], 1), np.percentile(ob[w], 99.5)), ("Lucy-Richardson", L(rv), "gray", 0, 4), ("Ours: average of 4 runs", L(img[s]), "gray", 0, 4), ("Star map (chance of a star)", pro, "magma", 0, 1), ("Point image from the map", L(pim), "gray", 0, 4))):
        e.imshow(im[w], cmap=cm, vmin=lo, vmax=hi, origin="lower", interpolation="nearest"); e.scatter(t["x"][m]-b, t["y"][m]-a, s=130, facecolors="none", edgecolors="#eda100", linewidths=1.5); e.set_xticks([]); e.set_yticks([]); r or e.set_title(nm, fontsize=11)
    ax[r, 0].set_ylabel("planted: "+", ".join(f"{z:.1f}" for z in np.sort(t["v"][m])))
fig.suptitle("Real m32 frame with planted stars (circled), F555W, 48 x 48 px patches chosen at random; the point image shows the 5 sigma list", x=.01, ha="left"); fig.tight_layout(); fig.savefig(D/"all/patches_real.png", dpi=110)
