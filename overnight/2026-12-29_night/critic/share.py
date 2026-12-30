"""Is the share-of-additions estimate fair? Repeat with strict matching (real sources claim their own entry, no star left out) and calibrate it on the simulated field."""
from lib import *
import io, contextlib
A = All(); M = {s: merge(A.n[s], added(s)) for s in (0, *FR)}; bins = np.arange(21, 24.5, .5); real = {}; plant = {}
for n in ("V7", "V5"):
    h, _, js, k0, th = run(M, A.T, *LISTS[n], zp=A.zp, mode="strict"); j = np.concatenate(js); ad_ = np.concatenate([np.where(q >= 0, M[s]["add"][q], False) for s, q in zip(FR, js)]); ok = j >= 0; vm = np.concatenate([np.where(q >= 0, M[s]["v"][q], 99) for s, q in zip(FR, js)])-A.zp; v0 = M[0]["v"]-A.zp; t = []; ex = 0; er = 0
    for l in bins:
        a = k0 & (v0 >= l) & (v0 < l+.5); q = ok & (vm >= l) & (vm < l+.5); pr, pp = M[0]["add"][a].mean(), ad_[q].mean(); ex += (pr-pp)*a.sum(); er += pp*(1-pp)/q.sum()*a.sum()**2; t.append(f"{l}: {100*pr:.1f}/{100*pp:.1f}+-{100*(pp*(1-pp)/q.sum())**.5:.1f}")
    print("REAL", n, "real list / planted, strict matching: "+"  ".join(t), f"| excess {ex:.0f} +- {er**.5:.0f} of {M[0]['add'][k0].sum()}")
import simscore as Z, evidence as V
with contextlib.redirect_stdout(io.StringIO()): g = Z.setup("paper_benchmark/cache/field.npz")
im = np.load(Z.W/"desk_field.npy").astype(float); p0, f0 = V.peaks(im); k = f0[:, 1] > 0; p0, f0 = p0[k], f0[k]; c = np.load(Z.W/"cat_T3e.npz"); q = c["added"] & (c["E"] > 3); P = np.r_[p0, np.c_[c["x"], c["y"]][q]]; F = np.r_[f0[:, 1], c["f"][q, 1]]; rank = np.r_[f0[:, 1], .7*c["f"][q, 1]]/881; ad = np.r_[np.zeros(len(p0), bool), np.ones(q.sum(), bool)]
ins = g["ins"](P); T, tv = g["T"], g["v"]; zs = None
m = (tv > 20) & (tv < 22); d, j = cKDTree(P[~ad & (rank > 10)]).query(T[m]); mg = -2.5*np.log10(np.clip(F, 1e-9, None)); zs = np.median((mg[~ad & (rank > 10)][j]-tv[m])[d < 1]); vs = mg-zs
for n, N in (("V7", 30471), ("V5", 48585)):
    th = np.sort(rank[ins])[-int(N*g["area"])]; L = ins & (rank >= th); cc = dict(p=P, v=vs); b = tv < 26; hit = greedy(T[b], tv[b], cc, L, 1.5, 1., 0.); used = np.zeros(len(P), bool); used[hit[hit >= 0]] = True; t = []
    for l in bins: a = L & (vs >= l) & (vs < l+.5); u = a & used; t.append(f"{l}: {100*ad[a].mean():.1f}/{100*ad[u].mean():.1f}")
    print("SIM", n, "whole list / entries that are true stars (one-to-one, 1.5 px, 1 mag): "+"  ".join(t), f"| additions {ad[L].sum()}, not matched {(ad & L & ~used).sum()}; network entries not matched {(~ad & L & ~used).sum()}")
    thb = np.sort(rank[ins & ~ad])[-int(N*g["area"])]; Lb = ins & ~ad & (rank >= thb); hb = greedy(T[b], tv[b], cc, Lb, 1.5, 1., 0.); print("    network-only list: matched", (hb >= 0).sum(), "of", Lb.sum(), "| with additions:", used.sum(), "of", L.sum())
