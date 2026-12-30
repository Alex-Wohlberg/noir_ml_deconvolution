"""
xb_avg.py {build NAME|score|n|scatter|bright}     the four-run average of cross against the rival

PASS RULE (fixed before the runs): pooled F555W 22.5-24, at the rival's 7 sigma
catalogue size, beat the rival by > 2 sigma in F555W alone AND not be behind with
both filters, at match radii 1 and 1.5 px.
"""
import os, pickle, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import ast_score as A, ast_diagnose as G, xb_score as X
C = Path(os.environ["XB_CACHE"]); R = ["", "_s10", "_s11", "_s12"]
SETS = {"avg4": ("cross", R), "avg3": ("cross", R[:3]), "avg2": ("cross", R[:2]), "avg2b": ("cross", R[2:]), "s10": ("cross", R[1:2]), "s11": ("cross", R[2:3]), "s12": ("cross", R[3:]), "old4": ("old", R)}
def job(x): n, s, sig = x; G.BASE, G.RUNS = str(A.R/X.ARMS[SETS[n][0]]), SETS[n][1]; return s, G.cat(("ours", s, 0, sig))
def get(n):
    if n in ("cross", "rival", "old", "solo"): q = X.load(0); return {s: q[n, s] for s in ("",)+G.S}
    return pickle.loads((C/f"avg_{n}.pkl").read_bytes())
v = np.concatenate([G.T[s]["v"] for s in G.S]); P = (v >= 22.5) & (v < 24)
if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "build":
        sig = A.noise()
        for n in sys.argv[2:]: (C/f"avg_{n}.pkl").write_bytes(pickle.dumps(dict(job((n, s, sig)) for s in ("",)+G.S)))
        sys.exit()
    ms = {"score": ["avg4", "cross", "old4", "rival"], "n": ["cross", "s10", "s11", "s12", "avg2", "avg2b", "avg3", "avg4", "rival"]}[mode]; cats = {(m, s): c for m in ms for s, c in get(m).items()}
    X.SS = lambda m: G.S; zp = {m: X.zeros(cats, m) for m in ms}; print("zero points", {m: {k: round(float(q), 3) for k, q in z.items()} for m, z in zp.items()})
    for name, rk in G.RANK.items():
        for cut in (10, 7, 5):
            n = int((rk(cats["rival", ""]) >= cut).sum())
            for rad in (1, 1.5):
                o = {m: X.run(cats, m, rk, n, zp[m], G.S, rad) for m in ms}; D = lambda a, b, q=P: "%+.1f+-%.1f" % tuple(100*z for z in X.diff(o[a], o[b], q))
                if mode == "n": print(f"{name:9s} {cut:2d}s {rad}px minus rival: "+"  ".join(f"{m} {D(m, 'rival')}" for m in ms[:-1])); continue
                print(f"\n{name} {cut} sigma N={n} match {rad}px: "+"  ".join(f"{m} {X.comp(o[m], P):.3f} (lim {X.half(o[m], v):.2f}, extra {o[m][2][P].mean():+.2f})" for m in ms)+f"\n   minus rival: avg4 {D('avg4','rival')}  single {D('cross','rival')}  old4 {D('old4','rival')} | avg4-single {D('avg4','cross')}  avg4-old4 {D('avg4','old4')}")
                print("   avg4-rival by F555W: "+"  ".join(f"{lo}: {D('avg4','rival',(v >= lo) & (v < lo+.5))}" for lo in np.arange(21, 25, .5)))
                if rad == 1:
                    ok = np.all([np.isfinite(o[m][3]) for m in ms], 0); r = np.random.default_rng(0); print("   colour scatter (bias): "+"  ".join(f"{lo}: "+"/".join(f"{A.mad(o[m][3][g]):.3f}({np.median(o[m][3][g]):+.3f})" for m in ("avg4", "cross", "rival"))+f" d={A.mad(o['avg4'][3][g])-A.mad(o['rival'][3][g]):+.3f}+-{np.std([A.mad(o['avg4'][3][i])-A.mad(o['rival'][3][i]) for i in (r.choice(np.flatnonzero(g), g.sum()) for _ in range(200))]):.3f}" for lo in np.arange(21, 24, .5) for g in [ok & (v >= lo) & (v < lo+.5)] if g.sum() > 25))
