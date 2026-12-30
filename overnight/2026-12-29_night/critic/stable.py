"""Do additions of the clean frame come back in frames 1-4 (away from planted stars)? The five frames share the same real noise: this tests the algorithm, not the stars."""
from lib import *
A = All(); a0 = added(0); M = {s: merge(A.n[s], added(s)) for s in (0, *FR)}; th = np.sort(M[0]["sv"])[-48585]; L = {s: M[s]["add"] & (M[s]["sv"] >= th) for s in M}
for s in FR:
    pl = cKDTree(np.c_[A.T[s]["x"], A.T[s]["y"]]); far = pl.query(M[0]["p"][L[0]])[0] > 12; d, _ = cKDTree(M[s]["p"][M[s]["sv"] >= th]).query(M[0]["p"][L[0]]); print(s, "clean additions far from planted stars", far.sum(), "found again within 0.5 px", (d[far] < .5).mean().round(4))
# around bright planted stars: additions that were not there on the clean frame. PSF of planted stars = nominal, model PSF = 'corrected'
for lo, hi in ((21, 21.5), (21.5, 22), (22, 22.5)):
    for r in (2, 3, 6):
        k0 = k1 = n = kn = 0
        for s in FR:
            t = A.T[s]; m = (t["v"] >= lo) & (t["v"] < hi); xy = np.c_[t["x"], t["y"]][m]; n += m.sum(); k1 += cKDTree(M[s]["p"][L[s]]).query_ball_point(xy, r, return_length=True).sum(); k0 += cKDTree(M[0]["p"][L[0]]).query_ball_point(xy, r, return_length=True).sum()
        print(f"planted V {lo}-{hi} ({n}): additions in list within {r} px per star: planted frame {k1/n:.3f}, same places on the clean frame {k0/n:.3f}")
c0 = M[0]; b = ~c0["add"]
for lo, hi in ((21, 21.5), (21.5, 22), (22, 22.5)):
    m = b & (c0["v"]-A.zp >= lo) & (c0["v"]-A.zp < hi); print(f"real stars V {lo}-{hi} ({m.sum()}): additions in list within 2 / 3 / 6 px per star", [round(cKDTree(c0["p"][L[0]]).query_ball_point(c0["p"][m], r, return_length=True).mean(), 3) for r in (2, 3, 6)])
