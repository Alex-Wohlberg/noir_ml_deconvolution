"""look.py TAG: are the stars of a saved catalogue (run_sim.py) real? By evidence, for added and network entries."""
import sys, numpy as np, simscore as Z; from scipy.spatial import cKDTree
c = np.load(Z.W/f"cat_{sys.argv[1]}.npz"); F = np.load(Z.C0.parents[2]/"paper_benchmark/cache/field.npz"); a = c["added"]; v = F["v"].astype(float); tr = cKDTree(np.c_[F["x"], F["y"]]); p = np.c_[c["x"], c["y"]]; sn = c["f"][:, 1]/881; br = cKDTree(np.c_[F["x"], F["y"]][v < 25]); dn = br.query(p)[0]
mv = 32.879435-2.5*np.log10(np.maximum(c["f"][:, 1], 1)); near = np.array([min([abs(v[q]-m) for q in L] or [9]) for L, m in zip(tr.query_ball_point(p, 1.5), mv)])
for nm, k in (("added", a), ("network", ~a)):
    print(nm, k.sum(), "fit S/N", np.percentile(sn[k], (5, 25, 50, 75, 95)).round(1), "E", np.percentile(c["E"][k], (5, 25, 50, 75, 95)).round(1), "frac", np.percentile(c["frac"][k], (5, 25, 50, 75, 95)).round(2))
    for lo, hi in ((0, 3), (3, 5), (5, 7), (7, 10), (10, 15), (15, 1e9)):
        m = k & (c["E"] >= lo) & (c["E"] < hi)
        if m.sum(): print(f"   E {lo}-{hi}: {m.sum()}, true star within 1.5 px and 1 mag {100*(near[m] < 1).mean():.0f}%, any V<25 within 1.5 px {100*(dn[m] < 1.5).mean():.0f}%, fit S/N {np.median(sn[m]):.1f}, S/N 2+: {(sn[m] > 2).sum()}, 5+: {(sn[m] > 5).sum()}")
