"""Score solver_quick.slurm's output with the project's own scorer (xb_score.py / ast_score.py), after the folders
cmd_xq25_cross* have been copied to ~/noir_ml/results/cmd_fullframe.
  XB_CACHE=<folder with xb_cats_0.pkl, or an empty one> python overnight/solver/score_quick.py [ARM] [RESULTS]
ARM: q25 (default), q25p, s89 or w47. Printed: planted-star completeness F555W 22.5-24, equal catalogue size, in points."""
import os, pickle, sys; sys.path[:0] = ["/home/alex/noir_ml/mycode"]; os.chdir("/home/alex/noir_ml/mycode")
from pathlib import Path
import numpy as np
import ast_score as A, ast_diagnose as G, xb_score as X
arm = sys.argv[1] if len(sys.argv) > 1 else "q25"; NEW = os.environ.get("NEWBASE", f"cmd_x{arm}_cross"); C = Path(os.environ["XB_CACHE"]); OLD = str(A.R/"cmd_xb_cross")
SETS = {"new8": (str(A.R/NEW), [""]), "new4a": (str(A.R/NEW), ["_a4"]), "new4b": (str(A.R/NEW), ["_b4"]), "new1": (str(A.R/NEW), ["_r0"]), "old4": (OLD, ["", "_s10", "_s11", "_s12"]), "old1": (OLD, ["_s10"])}
if arm == "s89": SETS = {"new4a": (str(A.R/NEW), [""]), **{k: SETS[k] for k in ("new1", "old4", "old1")}}      # 4 solves, not 8
if os.environ.get("SELFTEST"): SETS = {"new4a": SETS["old4"], "new1": SETS["old1"], "old4": SETS["old4"], "old1": SETS["old1"]}
cats = {}; base = X.load(0, arms={k: v for k, v in X.ARMS.items() if k in ("cross", "rival")}); cats.update({k: v for k, v in base.items() if k[0] == "rival"}); sig = A.noise()
for n, (b, r) in SETS.items():
    G.BASE, G.RUNS = b, r
    for s in ("",)+G.S: cats[n, s] = G.cat(("ours", s, 0, sig))
X.SS = lambda m: G.S; zp = {m: X.zeros(cats, m) for m in list(SETS)+["rival"]}; print("zero points", {m: round(float(z["v"]), 3) for m, z in zp.items()})
v = np.concatenate([G.T[s]["v"] for s in G.S]); f = lambda a, b, q: "%+.1f+-%.1f" % tuple(100*z for z in X.diff(o[a], o[b], q))
for name, rk in G.RANK.items():
    for cut in (7, 5):
        n = int((rk(cats["rival", ""]) >= cut).sum())
        for rad in (1, 1.5):
            o = {m: X.run(cats, m, rk, n, zp[m], G.S, rad) for m in zp}; P = (v >= 22.5) & (v < 24)
            print(f"{name} N={n} {rad}px  minus the rival: "+"  ".join(f"{m} {f(m, 'rival', P)}" for m in SETS)+"  || "+"  ".join(f"{a}-{b} {f(a, b, P)}" for a, b in (("new8", "old4"), ("new4a", "old4"), ("new4b", "old4"), ("new1", "old1")) if a in SETS))
            for a, b in (("new8", "old4"), ("new4a", "old4")) if rad == 1.5 else ():      # rule 3
                if a not in SETS: continue
                q = (v >= 23) & (v < 24); d = (o[a][3]-o[b][3])[q]; d = d[np.isfinite(d)]; print(f"     RULE 3: median colour shift F435W-F555W, {a} minus {b}, F555W 23-24, {len(d)} stars found by both: {np.median(d):+.3f} +- {1.253*A.mad(d)/len(d)**.5:.3f} mag")
            if rad == 1:
                for lo in np.arange(21, 24, .5):
                    q = (v >= lo) & (v < lo+.5); print(f"     F555W {lo}: "+"  ".join(f"{m} {f(m, 'rival', q)}" for m in SETS)+"   brightness error "+" ".join(f"{m} {A.mad(e[np.isfinite(e)]):.3f}" for m in o for e in [o[m][4][q]])+"   colour error "+" ".join(f"{m} {A.mad(e[np.isfinite(e)]):.3f}" for m in o for e in [o[m][3][q]]))
