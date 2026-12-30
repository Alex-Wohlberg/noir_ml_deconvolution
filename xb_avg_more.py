"""xb_avg_more.py {why|pull|bright}: follow-ups on the four-run average (see xb_avg.py)."""
import sys, numpy as np
from scipy.spatial import cKDTree
import ast_score as A, ast_diagnose as G, xb_score as X, xb_avg as V
v = V.v; true = np.concatenate([G.T[s]["b"]-G.T[s]["v"] for s in G.S]); mode = sys.argv[1]; X.SS = lambda m: G.S; ms = ["avg4", "cross", "rival"]
if mode != "bright": cats = {(m, s): c for m in ms for s, c in V.get(m).items()}; zp = {m: X.zeros(cats, m) for m in ms}
if mode == "why":
    n = int((cats["rival", ""]["sv"] >= 7).sum())
    for m in ms:
        r0 = cats[m, ""]["sv"]; th = np.sort(r0)[-n]; lab, dm, bg = [], [], []
        for s in G.S:
            c, t = cats[m, s], G.T[s]; j = X.find(c, c["sv"] >= th, t, zp[m]["v"]); d, i = cKDTree(c["p"]).query(np.c_[t["x"], t["y"]]); lab.append(np.where(j >= 0, 0, np.where(d > 1.5, 3, np.where(d > 1, 4, np.where(c["sv"][i] >= th, 1, 2))))); dm.append(np.where(d <= 1.5, c["v"][i]-zp[m]["v"]-t["v"], np.nan))
            q = cats["rival", ""]; w = q["sv"] > 15; bg.append(cKDTree(q["p"][w]).query(np.c_[t["x"], t["y"]])[0])
        lab, dm, bg = map(np.concatenate, (lab, dm, bg)); print(f"\n{m} F555W-only N={n}, cut {th:.1f} sigma")
        for lo in (22.5, 23, 23.5): g = (v >= lo) & (v < lo+.5); print(f"  {lo}: found {np.mean(lab[g]==0):.3f} | peak there, too weak {np.mean(lab[g]==2):.3f} | wrong brightness {np.mean(lab[g]==1):.3f} | peak 1-1.5 px off {np.mean(lab[g]==4):.3f} | no peak {np.mean(lab[g]==3):.3f} || mag error {np.nanmedian(dm[g]):+.2f}+-{A.mad(dm[g][np.isfinite(dm[g])]):.2f} || found by distance to nearest bright star <3 / 3-6 / >6 px: "+" / ".join(f"{np.mean(lab[g & k]==0):.2f} (n{(g & k).sum()})" for k in (bg < 3, (bg >= 3) & (bg < 6), bg >= 6)))
if mode == "pull":
    r = np.random.default_rng(2)
    for name, rk in G.RANK.items():
        for cut in (7, 5):
            n = int((rk(cats["rival", ""]) >= cut).sum()); o = {m: X.run(cats, m, rk, n, zp[m], G.S) for m in ms}; ok = np.all([np.isfinite(o[m][3]) for m in ms], 0); s = lambda k, j: np.polyfit(true[j], np.clip(o[k][3][j], -1, 1), 1)[0]
            for lo, hi in ((21, 22.5), (22.5, 24)):
                i = np.flatnonzero(ok & (v >= lo) & (v < hi)); b = [[s(m, j)-s("rival", j) for m in ms[:2]] for j in (r.choice(i, len(i)) for _ in range(200))]; print(f"{name:9s} {cut}s {lo}-{hi} n{len(i)} error slope per mag of true colour: "+"  ".join(f"{m} {s(m, i):+.3f}" for m in ms)+"  minus rival: "+"  ".join(f"{m} {s(m, i)-s('rival', i):+.3f}+-{e:.3f}" for m, e in zip(ms, np.std(b, 0))))
if mode == "bright":
    from scipy.ndimage import maximum_filter
    G.BASE = str(A.R/X.ARMS["cross"]); I = {}
    for k, runs in (("single", [""]), ("avg4", V.R)): G.RUNS = runs; I[k], C, a, P = G.tiles("ours", "", "f555w")
    I["rival"] = G.tiles("rival", "", "f555w")[0]; r = I["rival"]; e = np.zeros((128, 128), bool); e[14:-14, 14:-14] = True; pk = np.array(np.nonzero((r >= maximum_filter(r, (0, 9, 9))) & e)).T
    S = lambda m, h: np.array([I[m][t, y-h:y+h+1, x-h:x+h+1].sum() for t, y, x in pk]); mag = -2.5*np.log10(np.clip(S("rival", 4), 1, None)/P["exptime"])+P["stmag_zp"]+.121
    for hi in (19, 19.5, 20): g = mag < hi; print(f"brighter than {hi}: {g.sum()} stars; keeping <70% of the rival's light in 9 px: "+"  ".join(f"{m} {(S(m, 4)/S('rival', 4) < .7)[g].sum()}" for m in ("single", "avg4")))
