"""lib.py (critic): own scorer for the cached Method E fits. Frames 0-4 only. Only the network's own list comes from the frozen code."""
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.dont_write_bytecode = True
os.environ.pop("FINAL_LOOK", None); os.environ["FRAMES"] = "1 2 3 4"
EV = "/home/alex/noir_ml/mycode/overnight/2026-12-29_night/evidence"; sys.path.insert(0, EV)
import numpy as np, realscore as X
from pathlib import Path
from scipy.spatial import cKDTree
S = X.S; SC = np.array(X.SC); HERE = Path(__file__).resolve().parent; FR = (1, 2, 3, 4)
CACHE = HERE/"base.npz"
def nets():
    """network list per frame: p, light in network units (F435W, F555W), S/N in both."""
    if not CACHE.exists():
        o = {}
        for s in (0, *FR):
            c = X.cat(None, s)
            for k in ("p", "v", "b", "sv", "sb"): o[f"{k}{s}"] = c[k]
        np.savez(CACHE, **o)
    z = np.load(CACHE); return {s: {k: z[f"{k}{s}"] for k in ("p", "v", "b", "sv", "sb")} for s in (0, *FR)}
def tile_noise(p):
    i = np.rint(p).astype(int).clip(0, S.W-1); t = np.array([S.TILE[a, b] for a, b in zip(i[:, 1]//128, i[:, 0]//128)]); return np.c_[S.NO[S.B][t], S.NO[S.V][t]], S.EDGE[i[:, 1], i[:, 0]]
def mag(f, b): return -2.5*np.log10(np.clip(f, 1e-9, None)/S.MT[b]["photometry"]["exptime"])+S.MT[b]["photometry"]["stmag_zp"]
def added(s, tag="c3", Emin=3.):
    c = np.load(f"{EV}/work/real_{tag}_{s}.npz"); k = c["added"] & (c["E"] > Emin); p = np.c_[c["x"], c["y"]][k]; f = c["f"][k]; no, e = tile_noise(p)
    return dict(p=p[e], v=mag(f[e, 1]/SC[1], S.V), b=mag(f[e, 0]/SC[0], S.B), sv=f[e, 1]/no[e, 1], sb=f[e, 0]/no[e, 0], E=c["E"][k][e], fr=c["frac"][k][e], f=f[e])
def merge(n, a, qv=.7, qb=.7):
    o = {k: np.concatenate([n[k], a[k]]) for k in ("p", "v", "b")}; o["sv"] = np.r_[n["sv"], qv*a["sv"]]; o["sb"] = np.r_[n["sb"], qb*a["sb"]]; o["add"] = np.r_[np.zeros(len(n["v"]), bool), np.ones(len(a["v"]), bool)]; return o
def truth():
    T = {s: dict(np.load(S.D/f"m32_ast/ast{s}_stars.npz")) for s in FR}; return T
def greedy(xy, m, c, k, r, dm, zp):
    """one-to-one: nearest pairs first, each star and each entry used once -> entry per star or -1"""
    q = np.flatnonzero(k); L = cKDTree(c["p"][q]).query_ball_point(xy, r); I = np.repeat(np.arange(len(xy)), [len(l) for l in L]); J = q[np.concatenate([np.array(l, int) for l in L]).astype(int)]
    ok = abs(c["v"][J]-zp-m[I]) < dm; I, J = I[ok], J[ok]; d = np.hypot(*(c["p"][J]-xy[I]).T); out = np.full(len(xy), -1); used = set()
    for t in np.argsort(d):
        if out[I[t]] < 0 and J[t] not in used: out[I[t]] = J[t]; used.add(J[t])
    return out
def strict(xy, m, c, k, c0, k0, r, dm, zp):
    """as greedy, but the clean frame's listed sources claim their entry too (nearest pair first): an entry that is the real neighbour cannot serve the planted star"""
    q, q0 = np.flatnonzero(k), np.flatnonzero(k0); P = np.r_[xy, c0["p"][q0]]; M = np.r_[m, c0["v"][q0]-zp]; n = len(xy); L = cKDTree(c["p"][q]).query_ball_point(P, r); I = np.repeat(np.arange(len(P)), [len(l) for l in L]); J = q[np.concatenate([np.array(l, int) for l in L]).astype(int)]
    ok = abs(c["v"][J]-zp-M[I]) < dm; I, J = I[ok], J[ok]; d = np.hypot(*(c["p"][J]-P[I]).T); out = np.full(len(P), -1); u = np.zeros(len(c["v"]), bool)
    for t in np.argsort(d):
        if out[I[t]] < 0 and not u[J[t]]: out[I[t]] = J[t]; u[J[t]] = True
    return out[:n]
rk = lambda c, how: c["sv"] if how == "v" else np.minimum(c["sv"], c["sb"])
def run(C, T, how, N, r=1.5, dm=1., zp=0., mode="greedy", shift=None):
    th = np.sort(rk(C[0], how))[-N]; k0 = rk(C[0], how) >= th; h, f, j_ = [], [], []
    for s in FR:
        xy = np.c_[T[s]["x"], T[s]["y"]]; m = T[s]["v"]; k = rk(C[s], how) >= th
        if shift is not None: xy = shift[s]
        j = greedy(xy, m, C[s], k, r, dm, zp) if mode == "greedy" else strict(xy, m, C[s], k, C[0], k0, r, dm, zp); h.append(j >= 0); j_.append(j)
        f.append(greedy(xy, m, C[0], k0, r, dm, zp) >= 0)
    h, f = np.concatenate(h).astype(float), np.concatenate(f).astype(float)
    if mode == "strict": f = f*0          # the real sources already claimed theirs
    return h, f, j_, k0, th
comp = lambda o, m: 100*(o[0][m].mean()-o[1][m].mean())/(1-o[1][m].mean())
def jk(fn, cell):
    u = np.unique(cell); x = fn(np.ones(len(cell), bool)); j = np.array([fn(cell != c) for c in u]); return x, ((len(u)-1)/len(u)*((j-j.mean())**2).sum())**.5
LISTS = {"V7": ("v", 30471), "V5": ("v", 48585), "VB7": ("vb", 17527), "VB5": ("vb", 26542)}
class All:
    def __init__(s):
        s.T = truth(); s.n = nets(); al = lambda k: np.concatenate([s.T[f][k] for f in FR]); s.x, s.y, s.v, s.b = map(al, "xyvb"); s.fr = np.concatenate([np.full(len(s.T[f]["v"]), f) for f in FR]); s.cell = (s.y//256).astype(int)*8+(s.x//256).astype(int); s.P = (s.v >= 22.5) & (s.v < 24)
        e = []
        for f in FR:
            t = s.T[f]; m = (t["v"] > 20) & (t["v"] < 22); q = np.flatnonzero(s.n[f]["sv"] > 10); d, j = cKDTree(s.n[f]["p"][q]).query(np.c_[t["x"], t["y"]][m]); e.append((s.n[f]["v"][q[j]]-t["v"][m])[d < 1])
        s.zp = float(np.median(np.concatenate(e)))
        c0 = s.n[0]; tr = cKDTree(c0["p"]); s.close = np.array([any(c0["v"][l]-s.zp < v+.75) for l, v in zip(tr.query_ball_point(np.c_[s.x, s.y], 3), s.v)]) & s.P
