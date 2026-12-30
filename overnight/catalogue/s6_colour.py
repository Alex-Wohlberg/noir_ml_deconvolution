"""Which brightness window gives the best colours, per method? Same list (box ranking), same stars. Frames 1, 2."""
from feats import *
T = truth(DEV); S0 = (0,)+DEV; v = T["v"]; col = T["b"]-T["v"]; rng = np.random.default_rng(0)
W = {"box": lambda o, b: o["s"+b], "5x5": lambda o, b: o["a5"+b], "g0.8": lambda o, b: o["w0.8"+b], "g1.0": lambda o, b: o["w1.0"+b] if "w1.0"+b in o else o["w1"+b], "g1.3": lambda o, b: o["w1.3"+b], "g1.7": lambda o, b: o["w1.7"+b], "g1.3+0.5d": lambda o, b: o["w1.3"+b]+.5*o["d"+b], "g1.3+d": lambda o, b: o["w1.3"+b]+o["d"+b], "g1.7+0.5d": lambda o, b: o["w1.7"+b]+.5*o["d"+b]}
if __name__ == "__main__":
    for name, i in (("V", 1), ("both", 1)):
        res = {}
        for m in ("avg4", "rival"):
            tab = {s: table(m, s) for s in S0}
            for w, f in W.items():
                c = {s: cat(tab[s], fv=f(tab[s], V), fb=f(tab[s], B)) for s in S0}; z = zeros(c, DEV); c0 = {s: cat(tab[s]) for s in S0}; z0 = zeros(c0, DEV); th = np.sort(RANK[name](c0[0]))[-SIZES[name][i]]; e = []; ev = []
                for s in DEV: t = stars(s); j = find(c0[s], RANK[name](c0[s]) >= th, t, z0["v"], 1.); q = c[s]; ok = (j >= 0) & (q["fb"][j] > 0) & (q["fv"][j] > 0); e.append(np.where(ok, (q["b"]-q["v"])[j]-z["b"]+z["v"]-t["b"]+t["v"], np.nan)); ev.append(np.where(ok, q["v"][j]-z["v"]-t["v"], np.nan))
                res[m, w] = np.concatenate(e), np.concatenate(ev)
        ok = np.all([np.isfinite(r[0]) for r in res.values()], 0); print(f"\n{name} N={SIZES[name][i]}: colour scatter(bias) by F555W on the same {ok.sum()} stars, then pull 21-22.5 / 22.5-24, then F555W scatter(bias)")
        for (m, w), (r, rv) in res.items():
            B_ = [ok & (v >= lo) & (v < lo+.5) for lo in np.arange(21, 24, .5)]; sl = lambda g: np.polyfit(col[g], np.clip(r[g], -1, 1), 1)[0]
            print(f"  {m:6s}{w:10s}", "  ".join(f"{mad(r[g]):.3f}({np.median(r[g]):+.2f})" for g in B_), f"| {sl(ok & (v < 22.5)):+.3f} {sl(ok & (v >= 22.5)& (v < 24)):+.3f} |", " ".join(f"{mad(rv[g]):.3f}({np.median(rv[g]):+.2f})" for g in B_))
