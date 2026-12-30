"""score_nets.py   tasks 1A and 1B on fresh frames 111-118. Rules: RULES.md. Frozen scorer functions; frames and rival images live in this folder."""
import sys; from pathlib import Path; H0 = Path(__file__).resolve().parent; sys.path.insert(0, str(H0.parent/"hybrid"))
import numpy as np, hybrid as H; from concurrent.futures import ProcessPoolExecutor; S = H.S; F = tuple(range(111, 119)); BASE = H.mosaic
NETS = {"new12": ("new_1", "new_2"), "new_1": ("new_1",), "base_2": ("base_2",), "wide_1": ("wide_1",), "wide_2": ("wide_2",), "b3_1": ("b3_1",), "b3_2": ("b3_2",), "wide12": ("wide_1", "wide_2")}
def mosaic(arm, s, b):
    if arm == "rival": return BASE("rival", 0, b) if s == 0 else S.EDGE*0+H.desky(np.load(H0/f"frames/rl_ast{s}_{b}.npy").astype(float))
    return H.desky(np.mean([np.load(H0/f"small/sm_{n}_{s}.npy")[(S.B, S.V).index(b)].astype(float) for n in NETS[arm]], 0))
S.mosaic = mosaic; one = lambda j: (j, S.catalogue(*j))
def job(j): return j, S.catalogue(*j)
if __name__ == "__main__":
    arms = (*NETS, "rival")
    with ProcessPoolExecutor(3) as ex: cat = dict(ex.map(job, [(a, s) for a in arms for s in (0, *F)], chunksize=3))
    T = {s: dict(np.load(H0/f"frames/ast{s}_stars.npz")) for s in F}; zp = {a: S.zeros(cat, a, F, T) for a in arms}; al = lambda k: np.concatenate([T[s][k] for s in F]); v, col = al("v"), al("b")-al("v"); cell = (al("y")//256).astype(int)*8+(al("x")//256).astype(int); P = (v >= 22.5) & (v < 24); print(len(v), "planted", P.sum(), "at 22.5-24"); R = {}
    f = lambda z: "%+.1f+-%.1f" % z; J = lambda fn: S.jack(fn, cell)
    for nm, (how, N) in S.LISTS.items():
        o = {a: S.score(cat, a, F, T, zp[a], how, N) for a in arms}; C = lambda a, q: S.comp(o[a], P & q); print(f"\n{nm}: "+"  ".join(f"{a} {S.comp(o[a], P):.1f}" for a in arms)); print("  1A small (new_1+new_2) - rival", f(J(lambda q: C("new12", q)-C("rival", q))), "| by half mag 21..24.5: "+" ".join(f(J(lambda q: S.comp(o["new12"], q & m)-S.comp(o["rival"], q & m))) for l in (21, 21.5, 22, 22.5, 23, 23.5, 24) for m in [(v >= l) & (v < l+.5)]))
        for n in ("wide", "b3"): print(f"  1B {n} (mean of 2) - base (mean of 2)", f(J(lambda q: (C(n+"_1", q)+C(n+"_2", q)-C("new_1", q)-C("base_2", q))/2)), "| 23.5-24", f(J(lambda q: (lambda D: (D(n+"_1")+D(n+"_2")-D("new_1")-D("base_2"))/2)(lambda a: S.comp(o[a], q & (v >= 23.5) & (v < 24))))), "| spread of trainings", f"{C(n+'_1', P)-C(n+'_2', P):+.1f}", f"base {C('new_1', P)-C('base_2', P):+.1f}", "| both above both base:", min(C(n+'_1', P), C(n+'_2', P)) > max(C('new_1', P), C('base_2', P)))
        print("  wide12 - new12", f(J(lambda q: C("wide12", q)-C("new12", q))), " wide12 - rival", f(J(lambda q: C("wide12", q)-C("rival", q))))
        if nm == "both filters, 5 sigma":
            ok = np.all([np.isfinite(o[a][3]) for a in arms], 0); print("  pull of colour toward the average (slope of colour error on true colour), same stars, 22.5-23.5:"); m = ok & (v >= 22.5) & (v < 23.5)
            for a in arms: s, e = J(lambda q: np.polyfit(col[m & q], np.clip(o[a][3][m & q], -1, 1), 1)[0]); print(f"    {a:7s} {s:+.3f}+-{e:.3f}  scatter {S.A.mad(o[a][3][m]):.3f}")
