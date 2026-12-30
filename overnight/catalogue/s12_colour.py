"""Colours: image windows against PSF fits, on the improved lists. args: frames"""
from s11_swap import *
S = tuple(int(a) for a in sys.argv[1].split(",")); S0 = (0,)+S; T = truth(S); v = T["v"]; col = T["b"]-T["v"]; rng = np.random.default_rng(1)
def fitted(m, s, f, ta):
    z = np.load(CACHE/f"{f}_{m}_{s}_{'4.5' if f.endswith('45') else '2.5'}.npz".replace("45_", "_")); r = {}
    for b in BANDS: r[b] = np.zeros(len(z["k"])); r[b][z["k"]] = np.clip(z[f"{b}_{ta}"], 0, None)
    return r
def ests(m):
    E = {"box": lambda s, b: table(m, s)["s"+b], "g1.3": lambda s, b: g13(table(m, s), b), "mix": lambda s, b: improved(m, s)["s"+("v" if b == V else "b")], "g1.7": lambda s, b: table(m, s)["w1.7"+b]}
    for f, ta in (("fitfree", "inf"), ("fit", "inf"), ("fitfree45", "inf"), ("fittied", "0.5"), ("fittied", "1.5")):
        if (CACHE/f"{f}_{m}_{S[-1]}_{'4.5' if f.endswith('45') else '2.5'}.npz".replace("45_", "_")).exists(): E[f+ta] = (lambda f, ta: lambda s, b: fitted(m, s, f, ta)[b])(f, ta)
    return E
R = {}
for m in ("avg4", "rival"):
    lst = {s: improved(m, s) for s in S0}; z0 = zeros(lst, S); th = np.sort(lst[0]["sv"])[-SIZES["V"][1]]; J = {s: find(lst[s], lst[s]["sv"] >= th, stars(s), z0["v"], 1.) for s in S}
    for w, f in ests(m).items():
        e, zz = [], []
        for s in S:
            o, t, j = table(m, s), stars(s), J[s]; n = noise(); k = o["t"].astype(int); c = -2.5*np.log10(np.clip(f(s, B), 1e-9, None)*n[B][k]/np.clip(f(s, V), 1e-9, None)/n[V][k])+ZP[B]-ZP[V]; ok = (j >= 0) & (f(s, B)[j] > 0) & (f(s, V)[j] > 0); r = np.where(ok, c[j]-t["b"]+t["v"], np.nan); e.append(r); zz.append(r[t["v"] < 22])
        R[m, w] = np.concatenate(e)-np.nanmedian(np.concatenate(zz))
ok = np.all([np.isfinite(r) for r in R.values()], 0); G_ = [(lo, ok & (v >= lo) & (v < lo+.5)) for lo in np.arange(21, 24, .5)]; print(f"frames {S}, V N=30471, {ok.sum()} stars found by both methods; colour scatter+-err(bias)")
sl = lambda r, i: np.polyfit(col[i], np.clip(r[i], -1, 1), 1)[0]; bs = lambda f, g: np.std([f(rng.choice(np.flatnonzero(g), g.sum())) for _ in range(150)])
for (m, w), r in R.items(): print(f"  {m:6s}{w:14s}", " ".join(f"{mad(r[g]):.3f}+-{bs(lambda i: mad(r[i]), g):.3f}({np.median(r[g]):+.2f})" for _, g in G_), "| pull", " ".join(f"{sl(r, np.flatnonzero(g)):+.3f}+-{bs(lambda i: sl(r, i), g):.3f}" for g in (ok & (v < 22.5), ok & (v >= 22.5) & (v < 23), ok & (v >= 23) & (v < 24))))
