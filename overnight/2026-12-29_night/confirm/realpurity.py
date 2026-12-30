"""realpurity.py: entries of the WHOLE F555W lists that are not stars, on the real frame.
1 counting: a list of N entries holds sum over brightness of (real stars per magnitude) x (share of planted stars of that brightness that get their own entry). The difference of two lists of equal length
  needs no absolute count: false(E) - false(network) = - sum n(m) [C_E(m) - C_net(m)]. n(m) = corrected star list v2 (matches the real counts to about 5%); C from planted stars, real sources claiming their entries first.
2 share: additions (displaced network entries) are how much more common in the real list than among recovered planted stars of the same brightness?
3 admm: how often does the diffusion solver's image show a peak at additions (displaced entries), against planted stars found through such an entry, and against turned positions? (frames 1-4, images made before)"""
from myscore import *
A, B = Set("dev", False), Set("confirm", False); L = np.load(MY/"overnight/sim/new/m32_starlist_v2.npy")[:, 1]; ar = S.EDGE.mean(); bins = np.r_[19:25:.5]; rng = np.random.default_rng(7)
def catsets():
    """all frames of both sets in one structure"""
    C = {a: {0: A.C[a][0], **{f: A.C[a][f] for f in A.FR}, **{f: B.C[a][f] for f in B.FR}} for a in ("network", "Method E")}; return C, {**A.T, **B.T}, (*A.FR, *B.FR)
C, T, FR = catsets(); v = np.concatenate([T[f]["v"] for f in FR]); xy = np.concatenate([np.c_[T[f]["x"], T[f]["y"]] for f in FR]); cell = (xy[:, 1]//256).astype(int)*8+(xy[:, 0]//256).astype(int); zp = zero(C["network"], T, FR); fr = np.repeat(FR, [len(T[f]["v"]) for f in FR])
n = np.array([((L >= l) & (L < l+.5)).sum() for l in bins])*ar; print("real stars per half magnitude from 19:", n.round().astype(int), "| fainter than 25:", int((L >= 25).sum()*ar), "| zero point", round(zp, 3))
for nm, N in (("V7", 30471), ("V5", 48585)):
    print(f"\n{nm}, {N} entries"); o = {a: hits(C[a], T, FR, "v", N, zp, strict=True) for a in C}; h = {a: o[a][0] for a in C}
    for lab, use in (("all planted frames", np.ones(len(v), bool)), ("new frames 131-134 (to 24.5)", np.isin(fr, B.FR))):
        c = lambda a, q: np.array([h[a][q & use & (v >= l) & (v < l+.5)].mean() if (q & use & (v >= l) & (v < l+.5)).any() else 0 for l in bins])
        print("1", lab, "C network", c("network", v > 0).round(3), "\n    E - network", (c("Method E", v > 0)-c("network", v > 0)).round(3)); d = jk(lambda q: -(n*(c("Method E", q)-c("network", q))).sum(), cell); t = jk(lambda q: N-(n*c("network", q)).sum(), cell); e = jk(lambda q: N-(n*c("Method E", q)).sum(), cell); print(f"    false(E) - false(network), stars brighter than 25: {d[0]:+.0f} +- {d[1]:.0f} | entries not explained by stars < 25: network {t[0]:.0f} +- {t[1]:.0f}, E {e[0]:.0f} +- {e[1]:.0f}")
    r0, r1 = C["network"][0]["sv"], C["Method E"][0]["sv"]; tn, te = o["network"][4], o["Method E"][4]; cls = {"additions": ("Method E", lambda c: c["added"] & (c["sv"] >= te)), "displaced": ("network", lambda c: (c["sv"] >= tn) & (c["sv"] < te))}; O = np.load(HERE.parent/"critic/other.npz")
    for k, (a, sel) in cls.items():
        c0 = C[a][0]; i0 = np.flatnonzero(sel(c0)); v0 = c0["v"]-zp; k0 = o[a][3]; inc = np.concatenate([np.where(j >= 0, sel(C[a][f])[j], False) for f, j in zip(FR, o[a][2])]); vm = np.concatenate([np.where(j >= 0, C[a][f]["v"][j], 99) for f, j in zip(FR, o[a][2])])-zp
        def ex(q):
            s = 0
            for l in np.arange(21, 25, .5): u, w = k0 & (v0 >= l) & (v0 < l+.5), q & (vm >= l) & (vm < l+.5); s += (sel(c0)[u].mean()-inc[w].mean())*u.sum() if u.any() and w.any() else 0
            return s
        tr_ = lambda q: sum(n[i]*inc[w].mean() for i, l in enumerate(bins) for w in [q & (v >= l) & (v < l+.5)] if w.any()); z = jk(tr_, cell); print(f"1b {k}: {len(i0)} entries, of these stars < 25 by counting {z[0]:.0f} +- {z[1]:.0f} -> not such stars {len(i0)-z[0]:.0f} ({100-100*z[0]/len(i0):.0f}%); share of planted hits per bin", [round(float(inc[w].mean()), 3) for l in bins[4:] for w in [(v >= l) & (v < l+.5)]])
        z = jk(ex, cell); print(f"2 {k}: {len(i0)} entries, {z[0]:+.0f} +- {z[1]:.0f} more than planted stars explain ({100*z[0]/len(i0):+.0f}%)")
        def agree(f, p, others):
            q = O[f"admmp{f}"][O[f"admms{f}"] > 1.5]; dd, jj = cKDTree(others).query(p, k=2); s = dd[:, 0] < 1e-6; j = np.where(s, jj[:, 1], jj[:, 0]); w = p-others[j]; t = rng.uniform(np.pi/2, 3*np.pi/2, len(p)); turn = others[j]+np.c_[w[:, 0]*np.cos(t)-w[:, 1]*np.sin(t), w[:, 0]*np.sin(t)+w[:, 1]*np.cos(t)]
            if k == "additions": d2, j2 = cKDTree(q).query(others); g = np.ones(len(q), bool); g[j2[d2 < 1.5]] = False; q = q[g]
            tr = cKDTree(q); return tr.query(p)[0] < 1, tr.query(turn)[0] < 1
        ob = agree(0, c0["p"][i0], C["network"][0]["p"][r0 > 2]); pt, pv = [], []
        for f, j in zip(A.FR, o[a][2]): j = j[j >= 0]; j = j[sel(C[a][f])[j]]; pt.append(agree(f, C[a][f]["p"][j], C["network"][f]["p"][C["network"][f]["sv"] > 2])[0]); pv.append(C[a][f]["v"][j]-zp)
        pt, pv = np.concatenate(pt), np.concatenate(pv); tot = er = m_ = 0; txt = []; edges = [0, 23, 23.5, 24, 99]
        for lo, hi in zip(edges[:-1], edges[1:]):
            u, w = (v0[i0] >= lo) & (v0[i0] < hi), (pv >= lo) & (pv < hi)
            if u.sum() < 15 or w.sum() < 15: continue
            po, pf, pp = ob[0][u].mean(), ob[1][u].mean(), pt[w].mean(); x = (pp-po)/(pp-pf); s = np.hypot((pp*(1-pp)/w.sum())**.5*(po-pf)/(pp-pf)**2, (po*(1-po)/u.sum())**.5/(pp-pf)); tot += x*u.sum(); er += (s*u.sum())**2; m_ += u.sum(); txt.append(f"{lo}-{hi}: seen {po:.2f}, turned {pf:.2f}, planted {pp:.2f} (n {w.sum()})")
        print(f"3 {k}: not stars {tot:.0f} +- {er**.5:.0f} of {m_} | "+"; ".join(txt), flush=True)
