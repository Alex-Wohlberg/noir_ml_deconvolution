"""cmp.py REAL SIM: added stars per 1024 px field on the real clean frame and on the simulated field, by evidence and by distance to a bright star."""
import sys, numpy as np; from scipy.spatial import cKDTree
for f, area in ((f"work/real_{sys.argv[1]}_0.npz", 4), (f"work/cat_{sys.argv[2]}.npz", 1)):
    c = np.load(f); a = c["added"]; sn = c["f"][:, 1]/881; print(f, "network stars", int((~a).sum()/area), "chi2/px", np.percentile(c["chi"], (5, 50, 95, 99)).round(2))
    for lo, hi in ((3, 3.5), (3.5, 4), (4, 5), (5, 7), (7, 99)): m = a & (c["E"] >= lo) & (c["E"] < hi); print(f"   E {lo}-{hi}: {m.sum()/area:.0f}, fit S/N median {np.median(sn[m]):.1f}, no F555W light {100*(c['f'][m, 1] == 0).mean():.0f}%, S/N>5 {(sn[m] > 5).sum()/area:.0f}")
    p = np.c_[c["x"], c["y"]]
    for lo, hi in ((20, 60), (60, 200), (200, 1000), (1000, 1e9)):
        b = ~a & (sn >= lo) & (sn < hi); d, _ = cKDTree(p[b]).query(p[a & (sn > 2)]); r = np.array((0, 2, 3, 4, 6, 9, 13)); n = np.histogram(d, r)[0]; print(f"   per star of S/N {lo}-{hi:.0f} ({b.sum()/area:.0f}): added per px^2 (x1000) at r "+" ".join(f"{u}-{w}: {1000*k/b.sum()/np.pi/(w*w-u*u):.1f}" for u, w, k in zip(r[:-1], r[1:], n)))
