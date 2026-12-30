"""Tied PSF fits: effect on depth when used for ranking, and on colours when used only for brightness. Frames given on the command line (dev)."""
from feats import *
import catlib
m = sys.argv[1]; S = tuple(int(a) for a in sys.argv[2].split(",")); S0 = (0,)+S; T = truth(S); v = T["v"]; col = T["b"]-T["v"]
tab = {s: table(m, s) for s in S0}; ft = {s: dict(np.load(CACHE/f"fit_{m}_{s}_2.5.npz")) for s in S0}; ref = {"cats": {s: cat(tab[s]) for s in S0}}
def F(s, b, ta): r = np.zeros(len(tab[s]["x"])); r[ft[s]["k"]] = np.clip(ft[s][f"{b}_{ta}"], 0, None); return r
TA = (.3, .6, 1., 2., np.inf); CFG = (("V", 1), ("both", 1), ("V", 2), ("both", 2))
for ta in TA:
    line(f"{m} tau={ta} rank+mags", {s: cat(tab[s], F(s, V, ta), F(s, B, ta), F(s, V, ta), F(s, B, ta)) for s in S0}, ref, T, CFG, S)
    line(f"   mags only", {s: cat(tab[s], None, None, F(s, V, ta), F(s, B, ta)) for s in S0}, ref, T, CFG, S)
EST = {"box": None, "g1.3": lambda s, b: tab[s]["w1.3"+b], "g1.7": lambda s, b: tab[s]["w1.7"+b], **{f"fit {t}": (lambda t: lambda s, b: F(s, b, t))(t) for t in TA}}
z0 = zeros(ref["cats"], S)
for name, i in (("V", 1), ("both", 1)):
    n = SIZES[name][i]; th = np.sort(RANK[name](ref["cats"][0]))[-n]; J = {s: find(ref["cats"][s], RANK[name](ref["cats"][s]) >= th, stars(s), z0["v"], 1.) for s in S}; res = {}
    for w, f in EST.items():
        c = ref["cats"] if f is None else {s: cat(tab[s], fv=f(s, V), fb=f(s, B)) for s in S0}; z = zeros(c, S); e = []; ev = []
        for s in S: j, q, t = J[s], c[s], stars(s); ok = (j >= 0) & (q["fb"][j] > 0) & (q["fv"][j] > 0); e.append(np.where(ok, (q["b"]-q["v"])[j]-z["b"]+z["v"]-t["b"]+t["v"], np.nan)); ev.append(np.where(ok, q["v"][j]-z["v"]-t["v"], np.nan))
        res[w] = np.concatenate(e), np.concatenate(ev)
    ok = np.all([np.isfinite(r[0]) for r in res.values()], 0); print(f"\n{m} {name} N={n} same {ok.sum()} stars: colour scatter(bias) per 0.5 mag from 21 | pull 21-22.5, 22.5-24 | F555W scatter(bias)")
    for w, (r, rv) in res.items():
        g_ = [ok & (v >= lo) & (v < lo+.5) for lo in np.arange(21, 24, .5)]; sl = lambda g: np.polyfit(col[g], np.clip(r[g], -1, 1), 1)[0]
        print(f"  {w:8s}", "  ".join(f"{mad(r[g]):.3f}({np.median(r[g]):+.2f})" for g in g_), f"| {sl(ok & (v < 22.5)):+.3f} {sl(ok & (v >= 22.5) & (v < 24)):+.3f} |", " ".join(f"{mad(rv[g]):.3f}({np.median(rv[g]):+.2f})" for g in g_))
