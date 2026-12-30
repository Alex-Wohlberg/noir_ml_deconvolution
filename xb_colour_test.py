"""Is the difference in colour error between two methods real? Paired bootstrap on common recovered stars (equal catalogue size, rival at 7 sigma)."""
import numpy as np, ast_score as A, ast_diagnose as G, xb_score as X
cats = X.load(0); v = np.concatenate([G.T[s]["v"] for s in G.S]); true = np.concatenate([G.T[s]["b"]-G.T[s]["v"] for s in G.S]); r = np.random.default_rng(1)
for name, rk in G.RANK.items():
    n = int((rk(cats["rival", ""]) >= 7).sum()); o = {m: X.run(cats, m, rk, n, X.zeros(cats, m), G.S) for m in ("cross", "solo", "old", "rival")}
    for m in ("cross", "solo", "old"):
        ok = np.isfinite(o[m][3]) & np.isfinite(o["rival"][3]); q = f"{name:9s} {m:5s} minus rival, colour scatter:"
        for lo, hi in ((21, 21.5), (21.5, 22), (22, 22.5), (22.5, 23), (23, 24)):
            i = np.flatnonzero(ok & (v >= lo) & (v < hi)); d = lambda j: A.mad(o[m][3][j])-A.mad(o["rival"][3][j]); q += f"  {lo}-{hi} {d(i):+.3f}+-{np.std([d(r.choice(i, len(i))) for _ in range(300)]):.3f}"
        i = np.flatnonzero(ok & (v >= 22.5) & (v < 24)); s = lambda k, j: np.polyfit(true[j], np.clip(o[k][3][j], -1, 1), 1)[0]; b = [s(m, j)-s("rival", j) for j in (r.choice(i, len(i)) for _ in range(300))]
        print(q+f" | pull toward average colour, 22.5-24: {s(m, i)-s('rival', i):+.3f}+-{np.std(b):.3f}")
