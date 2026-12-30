"""hybrid.py   stars FOUND and RANKED by the one-pass small network, MEASURED on the diffusion solver's average image.
Uses the frozen scorer's functions (overnight/retrain/score_retrain.py) unchanged.   hybrid.py dev FRAMES...   (development: frames 1-4 only)"""
import sys; sys.path.insert(0, "/home/alex/noir_ml/mycode/overnight/retrain")
import numpy as np, score_retrain as S
from pathlib import Path
from scipy.ndimage import uniform_filter
from scipy.spatial import cKDTree
SM = Path("/home/alex/noir_ml/mycode/overnight/hybrid/small"); W = S.W; M0 = S.mosaic
def desky(f):
    o = np.zeros((W, W))
    for i, j in S.CO: t = f[i:i+128, j:j+128]; o[i:i+128, j:j+128] = t-S.A.sky_stats(t)[0]
    return o
def mosaic(arm, s, b):
    """arm: 'rival' | (base, runs) | ('small', trainings) | ('mix', ((base, run), ...))"""
    if arm == "rival": return M0(arm, s, b)
    if arm[0] == "small": return desky(np.mean([np.load(SM/f"sm_new_{r}_{s}.npy")[(S.B, S.V).index(b)].astype(float) for r in arm[1]], 0))
    if arm[0] == "mix":
        T = np.mean([np.load(S.A.R/f"{base}{'_ast'+str(s) if s else ''}{r}/{b}/val_recon.npy").reshape(-1, 128, 128).astype(float) for base, r in arm[1]], 0)/S.MT[b]["normalization"]["scale_a"]; o = np.zeros((W, W))
        for t, (i, j) in zip(T, S.CO): o[i:i+128, j:j+128] = t-S.A.sky_stats(t)[0]
        return o
    return M0(arm, s, b)
S.mosaic = mosaic
mag = lambda f, x: -2.5*np.log10(np.clip(f, 1e-9, None)/S.MT[x]["photometry"]["exptime"])+S.MT[x]["photometry"]["stmag_zp"]
def hybrid(small, solver, s, how="at", rank="small"):
    """small: catalogue of the small network. Light: 3x3 box of the solver image at the star's position ('at'), or at the solver's own peak within 1 px if there is one ('snap')."""
    c = {k: v.copy() for k, v in small.items()}; box = {b: 9*uniform_filter(mosaic(solver, s, b), 3) for b in (S.V, S.B)}; p = c["p"]
    if how == "snap": q = S.catalogue(solver, s)["p"]; d, j = cKDTree(q).query(p); p = np.where((d <= 1)[:, None], q[j], p)
    i = np.rint(p).astype(int).clip(0, W-1); f = {b: box[b][i[:, 1], i[:, 0]] for b in box}; c["v"], c["b"] = mag(f[S.V], S.V), mag(f[S.B], S.B)
    if rank != "small":
        t = np.array([S.TILE[a, e] for a, e in zip(i[:, 1]//128, i[:, 0]//128)])
        for k, b in (("sv", S.V), ("sb", S.B)):
            q = np.clip(f[b], 0, None)*S.MT[b]["normalization"]["scale_a"]/S.NO[b][t]; c[k] = q if rank == "solver" else np.sqrt(q*np.clip(c[k], 0, None))
    return c
def load(F): return {s: dict(np.load(S.D/f"m32_ast/ast{s}_stars.npz")) for s in F}
if __name__ == "__main__":
    F = [int(x) for x in sys.argv[2:]]; assert sys.argv[1] == "dev" and set(F) <= {1, 2, 3, 4}; T = load(F); A4 = ("cmd_xb_cross", ("", "_s10", "_s11", "_s12")); cat = {}
    for s in (0, *F):
        cat["rival", s] = S.catalogue("rival", s); cat["avg4", s] = S.catalogue(A4, s)
        for n, r in (("sm1", (1,)), ("sm2", (2,)), ("sm12", (1, 2))): cat[n, s] = S.catalogue(("small", r), s); cat[n+"+at", s] = hybrid(cat[n, s], A4, s)
        cat["sm12+snap", s] = hybrid(cat["sm12", s], A4, s, "snap"); cat["sm12+geo", s] = hybrid(cat["sm12", s], A4, s, "at", "geo"); cat["sm12+solrank", s] = hybrid(cat["sm12", s], A4, s, "at", "solver")
    arms = sorted({a for a, _ in cat}); zp = {a: S.zeros(cat, a, F, T) for a in arms}; al = lambda k: np.concatenate([T[s][k] for s in F]); v = al("v"); cell = (al("y")//256).astype(int)*8+(al("x")//256).astype(int); P = (v >= 22.5) & (v < 24)
    for nm, (how, N) in S.LISTS.items():
        o = {a: S.score(cat, a, F, T, zp[a], how, N) for a in arms}; print(f"\n{nm}")
        for a in arms:
            j = lambda b: "%+.1f+-%.1f" % S.jack(lambda q: S.comp(o[a], P & q)-S.comp(o[b], P & q), cell); e = lambda lo, hi: (lambda x: f"{np.median(x):+.3f}({S.A.mad(x):.3f})")((lambda x: x[np.isfinite(x)])(o[a][2][(v >= lo) & (v < hi)]))
            print(f"  {a:13s} {S.comp(o[a], P):5.1f} -avg4 {j('avg4')} -rival {j('rival')} | bins 21,22,22.5,23,23.5,24: "+" ".join(f"{S.comp(o[a], (v >= l) & (v < l+(1 if l == 21 else .5))):.1f}" for l in (21, 22, 22.5, 23, 23.5, 24))+f" | mag err 21-22 {e(21, 22)} 22.5-23 {e(22.5, 23)} 23-23.5 {e(23, 23.5)} | near {o[a][4][P].mean():+.3f}")
