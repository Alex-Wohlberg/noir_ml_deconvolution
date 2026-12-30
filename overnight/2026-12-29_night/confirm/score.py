from myscore import *
d = Set("confirm"); f = lambda z: "%+.1f+-%.1f" % z; kind = np.isin(d.fr, (133, 134)); print("planted 22.5-24", d.P.sum(), "neighbour", d.close.sum(), "zero points", {a: round(z, 3) for a, z in d.zp.items()}, "\nadditions in clean lists", {n: int(d.C["Method E"][0]["added"][rk(d.C["Method E"][0], h) >= np.sort(rk(d.C["Method E"][0], h))[-N]].sum()) for n, (h, N) in LISTS.items()})
for kw in (dict(), dict(strict=True), dict(r=1.), dict(dm=.5)):
    print("\n==", kw or "1.5 px, 1 mag")
    for n, (how, N) in LISTS.items():
        o = {a: hits(C, d.T, d.FR, how, N, d.zp[a], **kw) for a, C in d.C.items()}; print(n, " ".join(f"{a} {comp(q, d.P):.1f}" for a, q in o.items()), "(neighbour "+" ".join(f"{comp(q, d.close):.1f}" for q in o.values())+")")
        for a, b in (("Method E", "network"), ("Method E", "rival"), ("network", "rival")):
            D = lambda m: f(jk(lambda q: comp(o[a], m & q)-comp(o[b], m & q), d.cell)); print(f"   {a} - {b}: "+" | ".join(f"{w} {D(m)}" for w, m in d.win.items())+("" if kw else f" | planted PSF without errors {D(d.P & ~kind)}, neigh {D(d.close & ~kind)}, 21-25 {D(d.win['21-25'] & ~kind)}; with trail etc. {D(d.P & kind)}, neigh {D(d.close & kind)}, 21-25 {D(d.win['21-25'] & kind)} | frames "+" ".join(f"{comp(o[a], d.P & (d.fr == s))-comp(o[b], d.P & (d.fr == s)):+.1f}" for s in d.FR)), flush=True)
