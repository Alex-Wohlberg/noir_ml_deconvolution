"""combined method with 1, 2 and 4 solver runs doing the measuring (frames 1-4, reused). Rule: PLAN.md task 2."""
import sys; sys.path.insert(0, "/home/alex/noir_ml/mycode/overnight/hybrid")
import numpy as np, hybrid as H; S = H.S; F = (1, 2, 3, 4); X = "cmd_xb_cross"; R = {"1a": ("",), "1b": ("_s11",), "2a": ("", "_s10"), "2b": ("_s11", "_s12"), "4": ("", "_s10", "_s11", "_s12")}
T = H.load(F); cat = {}
for s in (0, *F):
    sm = S.catalogue(("small", (1, 2)), s)
    for n, r in R.items(): cat[n, s] = H.hybrid(sm, (X, r), s, "snap")
zp = {a: S.zeros(cat, a, F, T) for a in R}; v = np.concatenate([T[s]["v"] for s in F]); x, y = [np.concatenate([T[s][k] for s in F]) for k in "xy"]; cell = (y//256).astype(int)*8+(x//256).astype(int); P = (v >= 22.5) & (v < 24)
for nm, (how, N) in S.LISTS.items():
    o = {a: S.score(cat, a, F, T, zp[a], how, N) for a in R}; print(nm, " ".join(f"{a}: {S.comp(o[a], P):.1f} ({'%+.1f+-%.1f' % S.jack(lambda q: S.comp(o[a], P & q)-S.comp(o['4'], P & q), cell)})" for a in R))
    if nm in ("F555W, 5 sigma", "both filters, 5 sigma"):
        i = 2 if nm[0] == "F" else 3; ok = np.all([np.isfinite(o[a][i]) for a in R], 0)
        for lo, hi in ((21, 22.5), (22.5, 23), (23, 24)): m = ok & (v >= lo) & (v < hi); r = S.A.mad(o["4"][i][m]); print("   ", ("F555W", "colour")[i-2], lo, hi, " ".join(f"{a} {np.median(o[a][i][m]):+.3f} ({S.A.mad(o[a][i][m]):.3f}, x{S.A.mad(o[a][i][m])/r:.2f})" for a in R))
