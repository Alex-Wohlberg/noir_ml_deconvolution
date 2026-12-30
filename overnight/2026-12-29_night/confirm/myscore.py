"""myscore.py: own scorer (one-to-one, nearest pair first; chance matches of the clean frame removed; equal list length on the clean frame; paired jackknife over 64 cells of 256 px). It does not use score_retrain.score.
Only the list makers are the project's: the network's and the rival's catalogue (score_retrain.catalogue) and Method E's merge."""
import sys; sys.dont_write_bytecode = True; from fit import *; from scipy.spatial import cKDTree; S = M.S; H = M.H
LISTS = {"V7": ("v", 30471), "V5": ("v", 48585), "VB7": ("vb", 17527), "VB5": ("vb", 26542)}; rk = lambda c, how: c["sv"] if how == "v" else np.minimum(c["sv"], c["sb"])
netm = S.mosaic
def fitfile(f):
    """own fits; frames 1-4 (and the clean frame until mine is done): the stored fits of the same stamp"""
    p = M.FITS/f"{f}.npz"; p = p if p.exists() else E2/f"work/fits/{f}.npz"; assert f in (0, 1, 2, 3, 4, 131, 132, 133, 134) and str(np.load(p)["stamp"]) == M.STAMP; return p
def rivalcat(s):
    S.mosaic = lambda arm, q, b: H.desky(np.load(HERE/f"small/rl_{s}_{b}.npy").astype(float)); c = S.catalogue("rl", s); S.mosaic = netm; return c
def pairs(xy, m, p, v, r, dm):
    """one-to-one, nearest first, |v - m| < dm -> index of the entry for every star, or -1"""
    L = cKDTree(p).query_ball_point(xy, r); I = np.repeat(np.arange(len(xy)), [len(l) for l in L]); J = np.concatenate([np.array(l, int) for l in L]+[np.zeros(0, int)]).astype(int); k = abs(v[J]-m[I]) < dm; I, J = I[k], J[k]; o = np.full(len(xy), -1); u = np.zeros(len(p), bool)
    for t in np.argsort(np.hypot(*(p[J]-xy[I]).T), kind="stable"):
        if o[I[t]] < 0 and not u[J[t]]: o[I[t]] = J[t]; u[J[t]] = True
    return o
def zero(C, T, FR):
    e = []
    for s in FR: t = T[s]; m = (t["v"] > 20) & (t["v"] < 22); q = np.flatnonzero(C[s]["sv"] > 10); d, j = cKDTree(C[s]["p"][q]).query(np.c_[t["x"], t["y"]][m]); e.append((C[s]["v"][q[j]]-t["v"][m])[d < 1])
    return float(np.median(np.concatenate(e)))
def hits(C, T, FR, how, N, zp, r=1.5, dm=1., strict=False):
    """hit, chance (per planted star), entry index, clean-list mask, threshold. strict: listed clean-frame sources claim their own entry first come, first served by distance"""
    r0 = rk(C[0], how); th = np.sort(r0)[-N]; k0 = r0 >= th; h, f, js = [], [], []
    for s in FR:
        t = T[s]; xy, q = np.c_[t["x"], t["y"]], np.flatnonzero(rk(C[s], how) >= th); X, V_ = (np.r_[xy, C[0]["p"][k0]], np.r_[t["v"], C[0]["v"][k0]-zp]) if strict else (xy, t["v"]); j = pairs(X, V_, C[s]["p"][q], C[s]["v"][q]-zp, r, dm)[:len(xy)]; js.append(np.where(j >= 0, q[j], -1)); h.append(j >= 0); f.append(np.zeros(len(xy), bool) if strict else pairs(xy, t["v"], C[0]["p"][k0], C[0]["v"][k0]-zp, r, dm) >= 0)
    return np.concatenate(h).astype(float), np.concatenate(f).astype(float), js, k0, th
comp = lambda o, m: 100*(o[0][m].mean()-o[1][m].mean())/(1-o[1][m].mean())
def jk(fn, cell): u = np.unique(cell); j = np.array([fn(cell != c) for c in u]); return fn(np.ones(len(cell), bool)), ((len(u)-1)/len(u)*((j-j.mean())**2).sum())**.5
class Set:
    def __init__(s, name, rival=True):
        s.FR = tuple(M.SET["sets"][name]["frames"]); s.T = {f: dict(np.load(M.path(M.SET["sets"][name]["stars"], f))) for f in s.FR}; al = lambda k: np.concatenate([s.T[f][k] for f in s.FR]); s.v = al("v"); s.xy = np.c_[al("x"), al("y")]; s.fr = np.repeat(s.FR, [len(s.T[f]["v"]) for f in s.FR]); s.cell = (s.xy[:, 1]//256).astype(int)*8+(s.xy[:, 0]//256).astype(int)
        s.C = {"network": {f: M.base(f) for f in (0, *s.FR)}}; s.C["Method E"] = {f: M.merge(b, f, src=fitfile(f)) for f, b in s.C["network"].items()}
        if rival: s.C["rival"] = {f: rivalcat(f) for f in (0, *s.FR)}
        s.zp = {a: zero(c, s.T, s.FR) for a, c in s.C.items() if a != "Method E"}; s.zp["Method E"] = s.zp["network"]; s.P = (s.v >= 22.5) & (s.v < 24); c = s.C["network"][0]; q = c["sv"] >= 5; m0 = c["v"][q]-s.zp["network"]
        s.close = s.P & np.array([any(m0[l] < v+.75 for l in L) for L, v in zip(cKDTree(c["p"][q]).query_ball_point(s.xy, 3.), s.v)]); s.win = {"22.5-24": s.P, "neighbour": s.close, "21-25": (s.v >= 21) & (s.v < 25), "24-24.5": (s.v >= 24) & (s.v < 24.5), "19-22.5": s.v < 22.5}
