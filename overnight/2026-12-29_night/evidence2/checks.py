"""checks.py old|new [q p]...: truth-free and planted-star checks of the additions (frames 0-4 only), for given rank settings. old = round 1's fits (validation: the critic got 1724 not stars from the admm image, 1110 from the rival's).
1  agreement method of the critic (false2.py): do additions coincide with a peak of another method's image (admm mean, rival) as often as planted stars recovered through an addition do?
2  side of S/N > 20 stars on which additions lie, by colour; and their number per star and px^2"""
import sys, numpy as np, method as M; from scipy.spatial import cKDTree
S = M.S; O = np.load(M.HERE.parent/"critic/other.npz"); old = sys.argv[1] == "old"; d = M.Data("dev"); FR = d.FR; zp = d.zp["v"]; src = (lambda s: M.path("{evidence}/real_c3_{s}.npz", s)) if old else (lambda s: None)
def match(xy, m, c, k):
    q = np.flatnonzero(k); L = cKDTree(c["p"][q]).query_ball_point(xy, 1.5); I = np.repeat(np.arange(len(xy)), [len(l) for l in L]); J = q[np.concatenate([np.array(l, int) for l in L]).astype(int)]; ok = abs(c["v"][J]-zp-m[I]) < 1; I, J = I[ok], J[ok]; out = np.full(len(xy), -1); used = set()
    for t in np.argsort(np.hypot(*(c["p"][J]-xy[I]).T)):
        if out[I[t]] < 0 and J[t] not in used: out[I[t]] = J[t]; used.add(J[t])
    return out
def agree(nm, s, p, rng, r=1., cut=1.5):
    q = O[f"{nm}p{s}"][O[f"{nm}s{s}"] > cut]; b = d.base[s]; n = b["p"][b["sv"] > 2]; d2, j2 = cKDTree(q).query(n); cl = np.zeros(len(q), bool); cl[j2[d2 < 1.5]] = True; tr = cKDTree(q[~cl]); a = tr.query(p)[0] < r
    _, jj = cKDTree(n).query(p); v = p-n[jj]; t = rng.uniform(np.pi/2, 3*np.pi/2, len(p)); w = n[jj]+np.c_[v[:, 0]*np.cos(t)-v[:, 1]*np.sin(t), v[:, 0]*np.sin(t)+v[:, 1]*np.cos(t)]; return a, tr.query(w)[0] < r
def method1(C):
    th = np.sort(C[0]["sv"])[-48585]; L = {s: C[s]["added"] & (C[s]["sv"] >= th) for s in C}; i0 = np.flatnonzero(L[0]); mb = lambda v: np.digitize(v-zp, (22.5, 23, 23.5, 24)); rows = []; k0 = C[0]["sv"] >= th
    for s in FR:
        xy = np.c_[d.T[s]["x"], d.T[s]["y"]]; free = match(xy, d.T[s]["v"], C[0], k0) < 0; j = match(xy, d.T[s]["v"], C[s], C[s]["sv"] >= th); j = j[(j >= 0) & free]; rows.append((s, j[C[s]["added"][j]]))
    out = []
    for nm in ("admm", "rival"):
        rng = np.random.default_rng(1); obs = agree(nm, 0, C[0]["p"][i0], rng); ta = np.concatenate([agree(nm, s, C[s]["p"][j], rng)[0] for s, j in rows]); tb = np.concatenate([mb(C[s]["v"][j]) for s, j in rows]); b0 = mb(C[0]["v"][i0]); tot = n = 0; t = []
        for b, l in enumerate(("<22.5", "22.5-23", "23-23.5", "23.5-24", ">24")):
            m, q = b0 == b, tb == b
            if q.sum() < 15 or m.sum() < 15: t.append(f"{l} too few ({m.sum()}, {q.sum()})"); continue
            po, pf, pt = obs[0][m].mean(), obs[1][m].mean(), ta[q].mean(); ff = (pt-po)/(pt-pf); er = np.hypot((pt*(1-pt)/q.sum())**.5*(po-pf)/(pt-pf)**2, (po*(1-po)/m.sum())**.5/(pt-pf)); tot += ff*m.sum(); n += m.sum(); t.append(f"{l} {ff:.2f}+-{er:.2f}")
        out.append(f"{nm}: not stars {tot:.0f} of {n} ({100*tot/n:.0f}%) [{', '.join(t)}]")
    return out
def sides(C):
    th = np.sort(C[0]["sv"])[-48585]; c = C[0]; a = c["added"] & (c["sv"] >= th); n = ~c["added"]; col = c["b"]-c["v"]; w = abs(col-np.median(col[n & (c["sv"] > th)])) > 1; B = n & (c["sv"] > 20); t, j = cKDTree(c["p"][B]).query(c["p"][a]); k = t < 3; v = (c["p"][a]-c["p"][B][j])[k]; W = w[a][k]; f = lambda q: f"{(q > 0).mean():.3f}+-{.5/len(q)**.5:.3f} (n {len(q)})"
    o = [f"+x side, all {f(v[:, 0])}, off-colour {f(v[W, 0])}, on-colour {f(v[~W, 0])}; +y side, all {f(v[:, 1])}, off-colour {f(v[W, 1])}; off-colour share of additions {100*w[a].mean():.1f}%"]
    for lo, hi in ((20, 60), (60, 200), (200, 1e9)):
        q = c["p"][n & (c["sv"] >= lo) & (c["sv"] < hi)]; t, j = cKDTree(q).query(c["p"][a]); x = (c["p"][a]-q[j])[t < 3][:, 0]; o.append(f"   S/N {lo}-{hi:.0f}: {len(q)} stars, +x {f(x)}, additions per 1000 stars and px^2 at 0-2, 2-3 px: {1000*(t < 2).sum()/len(q)/4/np.pi:.1f}, {1000*((t >= 2) & (t < 3)).sum()/len(q)/5/np.pi:.1f}")
    return o
if __name__ == "__main__":
    z = [float(q) for q in sys.argv[2:]] or [M.SET["rank"]["q"], M.SET["rank"]["p"]]
    for q, p in zip(z[::2], z[1::2]):
        C = {s: M.merge(d.base[s], s, q, p, src=src(s)) for s in (0, *FR)}; print(f"== {sys.argv[1]} fits, q {q} p {p}, F555W 5 sigma list"); print("\n".join(method1(C)+sides(C)), flush=True)
