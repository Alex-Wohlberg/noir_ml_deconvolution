"""test.py   the one look at frames 101-108. Rule: RULE.md. All scoring functions come from the frozen scorer through hybrid.py."""
import numpy as np, hybrid as H; from concurrent.futures import ProcessPoolExecutor; S = H.S; F = tuple(range(101, 109))
ALL4 = ("mix", tuple((b, r) for b in ("cmd_xb_cross", "cmd_sky2_cross") for r in ("_s10", "_s11")))
def one(s):
    c = {"rival": S.catalogue("rival", s), "all4": S.catalogue(ALL4, s), "small": S.catalogue(("small", (1, 2)), s)}; c["hyb"] = H.hybrid(c["small"], ALL4, s, "snap")
    for r in (1, 2): c[f"hyb{r}"] = H.hybrid(S.catalogue(("small", (r,)), s), ALL4, s, "snap")
    return s, c
if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex: cat = {(a, s): c for s, d in ex.map(one, (0, *F)) for a, c in d.items()}
    T = H.load(F); arms = ("hyb", "all4", "rival", "small", "hyb1", "hyb2"); zp = {a: S.zeros(cat, a, F, T) for a in arms}; al = lambda k: np.concatenate([T[s][k] for s in F]); v, col = al("v"), al("b")-al("v"); cell = (al("y")//256).astype(int)*8+(al("x")//256).astype(int); fr = np.concatenate([np.full(len(T[s]["v"]), s) for s in F]); P = (v >= 22.5) & (v < 24)
    print(len(v), "planted,", P.sum(), "at 22.5-24; zero points", {a: np.round(list(z.values()), 3).tolist() for a, z in zp.items()}); R, O = {}, {}; bins = [(21, 21.5), (21.5, 22), (22, 22.5), (22.5, 23), (23, 23.5), (23.5, 24), (24, 24.5), (24.5, 25)]
    dif = lambda o, a, b, m: S.jack(lambda q: S.comp(o[a], m & q)-S.comp(o[b], m & q), cell); f = lambda z: f"{z[0]:+.1f}+-{z[1]:.1f}"
    for nm, (how, N) in S.LISTS.items():
        o = O[nm] = {a: S.score(cat, a, F, T, zp[a], how, N) for a in arms}; print(f"\n{nm}, {N}: "+"  ".join(f"{a} {S.comp(o[a], P):.1f}" for a in arms)+"\n  extra sources within 6 px per star: "+"  ".join(f"{a} {o[a][4][P].mean():+.3f}" for a in arms))
        for a, b in (("hyb", "all4"), ("hyb", "rival"), ("all4", "rival"), ("small", "all4"), ("hyb1", "all4"), ("hyb2", "all4")): R[nm, a, b] = dif(o, a, b, P); print(f"  {a:5s} - {b:5s} {f(R[nm, a, b])} | "+"  ".join(f"{l}: {f(dif(o, a, b, m))}" for l, h in bins for m in [(v >= l) & (v < h)] if m.sum() > 20))
    a0 = "F555W, 7 sigma"; o = O[a0]; G = {n: dif(o, "hyb", "all4", P & m) for n, m in (("blue", col < .3), ("red", col >= .3))}; print("\nby frame hyb - all4 / hyb - rival: "+"  ".join(f"{s} {S.comp(o['hyb'], P & (fr == s))-S.comp(o['all4'], P & (fr == s)):+.1f}/{S.comp(o['hyb'], P & (fr == s))-S.comp(o['rival'], P & (fr == s)):+.1f}" for s in F)); print("by colour", {n: f(z) for n, z in G.items()})
    e = {}; print("\nF555W error median (scatter)")
    for lo in np.arange(19, 24, .5):
        m = (v >= lo) & (v < lo+.5)
        if m.sum() > 20:
            for a in arms[:4]: q = o[a][2][m]; q = q[np.isfinite(q)]; e[a, lo] = np.median(q), S.A.mad(q)
            print(f"  {lo} n{m.sum():5d}  "+"  ".join(f"{a} {e[a, lo][0]:+.3f} ({e[a, lo][1]:.3f})" for a in arms[:4]))
    o5 = O["both filters, 5 sigma"]; ok = np.all([np.isfinite(o5[a][3]) for a in arms[:4]], 0); print("colour error, same stars, median (scatter)")
    for lo in (21, 22, 22.5, 23, 23.5):
        for n, c in (("blue", col < .3), ("red", col >= .3)): m = ok & c & (v >= lo) & (v < lo+(1 if lo == 21 else .5)); print(f"  {lo} {n:4s} n{m.sum():5d}  "+"  ".join(f"{a} {np.median(o5[a][3][m]):+.3f} ({S.A.mad(o5[a][3][m]):.3f})" for a in arms[:4])) if m.sum() > 20 else None
    z, r = R[a0, "hyb", "all4"], R[a0, "hyb", "rival"]; m2 = lambda a: S.A.mad((lambda x: x[np.isfinite(x)])(o[a][2][(v >= 21) & (v < 22)])); B = [dif(o, "hyb", "all4", (v >= l) & (v < h)) for l, h in bins[:6]]
    L = [("hyb - all4 >= +1.0 and > 2 sigma", z[0] >= 1 and z[0] > 2*z[1]), ("hyb - rival >= +1.5 and > 2 sigma", r[0] >= 1.5 and r[0] > 2*r[1])]+[(f"training {i} alone above all4", R[a0, f"hyb{i}", "all4"][0] > 0) for i in (1, 2)]+[(f"not below -1: {n}", R[n, "hyb", "all4"][0] >= -1) for n in S.LISTS if n != a0]+[("no bin 21-24 worse than -1 at 2 sigma", all(b[0]+2*b[1] >= -1 for b in B))]+[(f"not below -1: {n} stars", G[n][0] >= -1) for n in G]+[("F555W error within 0.05, 19-22.5", all(abs(e["hyb", l][0]) <= .05 for l in np.arange(19, 22.5, .5) if ("hyb", l) in e)), ("scatter at 21-22 and 22-22.5 at most 1.05 x all4", m2("hyb") <= 1.05*m2("all4") and e["hyb", 22.][1] <= 1.05*e["all4", 22.][1])]
    print("\nVERDICT"); [print("  "+("yes" if k else "NO ")+"  "+n) for n, k in L]; print("PASS" if all(k for _, k in L) else "REJECT" if z[0]+2*z[1] < 1 else "UNDECIDED")
