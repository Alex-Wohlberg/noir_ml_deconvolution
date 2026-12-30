"""Two-scale detection: smoothed peaks (good for faint stars) plus sharp peaks that are strong and that the smoothing swallowed (close pairs)."""
from s11_swap import *
def g3(m, s, b, y, x, fy, fx):   # calibrated sigma 1.3 window
    q = table(m, 0); k = q["s"+b] > 30; c = np.median(q["s"+b][k]/q["w1.3"+b][k]); return c*at(maps(m, s, 1.3)[b], fy, fx)
def two(m, s, cut, ws=.4, comb=.5, w=.7, sep=1.5, mix=True, pr=0.):
    n = noise(); nt = stitch(np.repeat(np.repeat((n[V]/n[B])[:, None, None], 128, 1), 128, 2)); o = table(m, s); im = {b: image(m, s, b) for b in BANDS}
    d = G(im[V], ws)+comb*nt*G(im[B], ws); y, x = np.nonzero(tmax(d)); fx, fy = subpix(d, y, x); h = d[y, x]/n[V][tile_of(y, x)]
    P0 = np.c_[o["x"], o["y"]]; dd, j = cKDTree(P0).query(np.c_[fx, fy], 2); g = (h > cut)
    # smoothed peaks owning >1 strong sharp peak within reach are replaced by the sharp ones
    near = cKDTree(np.c_[fx[g], fy[g]]).query_ball_point(P0, 2.2, return_length=True); T0 = cKDTree(np.c_[fx[g], fy[g]]); own, jj = T0.query(np.c_[o["x"], o["y"]])
    A1 = np.c_[fx[g], fy[g]]; dist, _ = cKDTree(P0).query(A1); add = dist > sep if sep > 0 else np.ones(len(A1), bool)
    # nearest smoothed peak of an added star: move it to the sharp peak that dominates it
    keep = np.ones(len(P0), bool); lost = np.flatnonzero(add)
    if len(lost):
        dn, k0 = cKDTree(P0).query(A1[lost]); mv = np.unique(k0[dn < 3.]); ds, js = T0.query(P0[mv]); ok = ds < 1.5; P0 = P0.copy(); P0[mv[ok]] = A1[js[ok]]
    X_ = np.r_[P0, A1[add]]; fx, fy = X_.T.astype(float); x, y = np.round(fx).astype(int), np.round(fy).astype(int); t = tile_of(y, x); f = {}
    for b in BANDS: f[b] = box(im[b])[y, x]; f[b] = .5*(f[b]+g3(m, s, b, y, x, fy, fx)) if mix else f[b]
    return make(fx, fy, f[V], f[B], f[V]/n[V][t], f[B]/n[B][t]), int(add.sum())
if __name__ == "__main__":
    T = truth(DEV); S0 = (0,)+DEV; CFG = (("V", 1), ("both", 1), ("V", 2), ("both", 2)); v = T["v"]
    for m in ("avg4", "rival"):
        ref = {"cats": {s: baseline(m, s) for s in S0}}; line(m+" improved", {s: improved(m, s) for s in S0}, ref, T, CFG)
        for cut in (.7, 1., 1.5, 2.5, 4.):
            r = {s: two(m, s, cut) for s in S0}; c = {s: q[0] for s, q in r.items()}; line(f"{m} two-scale {cut} +{r[0][1]}", c, ref, T, CFG)
            o = score(c, DEV, "V", 30471, 1.5); print("      22.5-23 at 1.5 px %+.1f  21-22.5 %+.1f"%(diff(o, ref["V", 1, 1.5], (v >= 22.5) & (v < 23))[0], diff(o, ref["V", 1, 1.5], v < 22.5)[0]), flush=True)
