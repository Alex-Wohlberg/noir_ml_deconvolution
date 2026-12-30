"""rival, rival + E, network, network + E at equal list length, frames 131-134"""
import sys; sys.path[:0] = ["/home/alex/noir_ml/mycode/overnight/2026-12-29_night/confirm", "/home/alex/noir_ml/mycode/overnight/2026-12-29_night/confirm/rival_e"]
from myscore import *; import fit_rival as R
d = Set("confirm", False); C = {"network": d.C["network"], "network+E": d.C["Method E"]}; R.use_rival(); b = {s: M.base(s) for s in (0, *d.FR)}; C["rival"] = b; C["rival+E"] = {s: M.merge(b[s], s) for s in b}
def noE(q, p): return {s: M.merge(b[s], s, q, p) for s in b}
C["rival+E q1"] = noE(1., 1.); C["rival+E q.5"] = noE(.5, 1.); zp = {a: zero(b if a.startswith("rival") else C["network"], d.T, d.FR) for a in C}; print("zero points", {a: round(z, 3) for a, z in zp.items()}); f = lambda z: "%+.1f+-%.1f" % z; kind = np.isin(d.fr, (133, 134)); W = {"22.5-24": d.P, "neigh": d.close, "21-24.5": d.win["21-25"], "clean PSF": d.P & ~kind, "clean neigh": d.close & ~kind, "trail": d.P & kind, "trail neigh": d.close & kind}
for n, (how, N) in LISTS.items():
    o = {a: hits(c, d.T, d.FR, how, N, zp[a]) for a, c in C.items()}; k = {a: int(C[a][0]["added"][o[a][3]].sum()) for a in C}; print(f"\n{n}  "+"  ".join(f"{a} {comp(q, d.P):.1f}/{comp(q, d.close):.1f} (added {k[a]})" for a, q in o.items()))
    for x, y in (("rival+E", "rival"), ("network+E", "rival+E"), ("network", "rival"), ("network+E", "network"), ("rival+E", "network"), ("rival+E q1", "rival"), ("rival+E q.5", "rival"), ("network+E", "rival+E q1")): print(f"   {x} - {y}: "+" | ".join(f"{w} {f(jk(lambda q: comp(o[x], m & q)-comp(o[y], m & q), d.cell))}" for w, m in W.items()), flush=True)
