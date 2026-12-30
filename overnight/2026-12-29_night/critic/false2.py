"""How many additions on the real frame are not stars? Calibrated on planted stars that Method E recovered through an ADDED entry (true by construction)."""
from lib import *
A = All(); H = X.H; A4 = ("cmd_xb_cross", ("", "_s10", "_s11", "_s12")); S.mosaic = H.mosaic; fn = HERE/"other.npz"
if not fn.exists():
    o = {}
    for nm, arm in (("admm", A4), ("rival", "rival")):
        for s in (0, *FR): c = S.catalogue(arm, s); o[f"{nm}p{s}"] = c["p"]; o[f"{nm}s{s}"] = c["sv"]
    np.savez(fn, **o)
O = np.load(fn); M = {s: merge(A.n[s], added(s)) for s in (0, *FR)}; th = np.sort(M[0]["sv"])[-48585]; L = {s: M[s]["add"] & (M[s]["sv"] >= th) for s in M}; E = run(M, A.T, "v", 48585, zp=A.zp)
rng = np.random.default_rng(1)
def agree(nm, s, p, r=1., cut=1.5):
    """share of p with a peak of the other image within r that no network star claims; and the same after turning p about its nearest network star"""
    q = O[f"{nm}p{s}"][O[f"{nm}s{s}"] > cut]; n = A.n[s]["p"][A.n[s]["sv"] > 2]; d, j = cKDTree(n).query(q); d2, j2 = cKDTree(q).query(n); claimed = np.zeros(len(q), bool); claimed[j2[(d2 < 1.5)]] = True; tr = cKDTree(q[~claimed]); a = tr.query(p)[0] < r
    dd, jj = cKDTree(n).query(p); v = p-n[jj]; t = rng.uniform(np.pi/2, 3*np.pi/2, len(p)); w = n[jj]+np.c_[v[:, 0]*np.cos(t)-v[:, 1]*np.sin(t), v[:, 0]*np.sin(t)+v[:, 1]*np.cos(t)]; return a, tr.query(w)[0] < r
mbin = lambda v: np.digitize(v-A.zp, (22.5, 23, 23.5, 24)); tru = {}; big = {}
i0 = np.flatnonzero(L[0]); vb0 = mbin(M[0]["v"][i0]); near = lambda s, p: cKDTree(A.n[s]["p"][A.n[s]["sv"] > 20]).query(p)[0] < 3
colr = lambda s, i: M[s]["b"][i]-M[s]["v"][i]; nl = ~M[0]["add"] & (M[0]["sv"] > th)
ridge = lambda c: abs(c-np.median(colr(0, nl))) > 1
rows = []
for si, s in enumerate(FR):
    j = E[2][si]; h = (j >= 0) & ~(E[1][A.fr == s] > 0); j = j[h]; k = M[s]["add"][j]; j = j[k]; tc = (A.T[s]["b"]-A.T[s]["v"])[h][k]; rows.append((s, j, tc))
print("planted stars recovered through an added entry:", sum(len(j) for _, j, _ in rows))
for nm in ("admm", "rival"):
    obs = agree(nm, 0, M[0]["p"][i0]); tv = [agree(nm, s, M[s]["p"][j]) for s, j, _ in rows]; ta, tr_ = np.concatenate([t[0] for t in tv]), np.concatenate([t[1] for t in tv]); tb = np.concatenate([mbin(M[s]["v"][j]) for s, j, _ in rows]); tot = 0
    for b, l in enumerate(("<22.5", "22.5-23", "23-23.5", "23.5-24", ">24")):
        m, q = vb0 == b, tb == b
        if q.sum() < 15 or m.sum() < 15: print(nm, l, "too few", m.sum(), q.sum()); continue
        po, pf, pt = obs[0][m].mean(), obs[1][m].mean(), ta[q].mean(); ff = (pt-po)/(pt-pf); tot += ff*m.sum(); print(f"{nm} {l}: real additions {m.sum()} agree {po:.3f}, turned {pf:.3f}; planted {q.sum()} agree {pt:.3f} -> not stars {ff:.2f} +- {np.hypot((pt*(1-pt)/q.sum())**.5*(po-pf)/(pt-pf)**2, (po*(1-po)/m.sum())**.5/(pt-pf)):.2f}")
    print(nm, "total not stars", round(tot))
w0 = ridge(colr(0, i0)); wt = np.concatenate([ridge(colr(s, j)) for s, j, _ in rows]); wtrue = np.concatenate([ridge(t) for *_, t in rows]); print("wild colour (>1 mag from the ridge): real additions", w0.mean().round(3), "planted recovered by an addition", wt.mean().round(3), "their TRUE colours", wtrue.mean().round(3))
nb = near(0, M[0]["p"][i0]); print("real additions within 3 px of an S/N>20 star", nb.mean().round(3), "wild there", w0[nb].mean().round(3), "elsewhere", w0[~nb].mean().round(3)); c = colr(0, i0); med = np.median(colr(0, nl)); print("wild: too red", (c[w0] > med).mean().round(3), "too blue", (c[w0] < med).mean().round(3))
# additions around planted bright stars that no clean-frame source explains
for lo, hi in ((21, 21.5), (21.5, 22), (22, 22.5), (22.5, 23.5)):
    n = bad = al = 0
    for s in FR:
        t = A.T[s]; m = (t["v"] >= lo) & (t["v"] < hi); xy = np.c_[t["x"], t["y"]][m]; n += m.sum(); p = M[s]["p"][L[s]]; g = cKDTree(p).query_ball_point(xy, 3); c0 = cKDTree(M[0]["p"][M[0]["sv"] > .6*th])
        for x_, l in zip(xy, g):
            for q in l:
                if np.hypot(*(p[q]-x_)) < 1.5 and False: continue
                al += 1; bad += c0.query(p[q])[0] > 1.5
    print(f"around planted V {lo}-{hi}: additions within 3 px per star {al/n:.3f}, of these with no clean-frame source within 1.5 px {bad/n:.3f}")
