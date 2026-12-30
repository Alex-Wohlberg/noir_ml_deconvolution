"""Which filter has the lopsided PSF error? Mean residual of isolated bright stars after a free fit of light, position, widths and sky (corrected PSF), in % of the star's peak."""
from lib import *
import evidence as V
z = np.load(V.MY/"paper_benchmark/cache/field.npz"); KEY = (1e-9, X.PSFMOD)
for nm, obs, f, key in (("real", X.observed(0), "real_e0_0", KEY), ("sim", z["obs"].astype(float), "cat_T3", (1e-9, None))):
    c = np.load(f"{EV}/work/{f}.npz"); a = c["added"]; p = c["start"][~a]; s = c["net"][~a, 1]/881; H = obs.shape[-1]; r = 6; L = cKDTree(p).query_ball_point(p, 8); g = [i for i in np.flatnonzero((s > 80) & (s < 600)) if np.all((p[i] > 12) & (p[i] < H-13)) and sum(s[k] for k in L[i] if k != i) < .15*s[i]]; R = {0: [], 1: []}
    for i in g:
        x0, y0 = np.rint(p[i]).astype(int); u, v = p[i, 0]-x0+r, p[i, 1]-y0+r; st = lambda dx=0, dy=0: V.stamps(np.array([u+dx]), np.array([v+dy]), 13, 13, key); q = st(); e = .25; sx, tx, sy, ty = st(e), st(-e), st(0, e), st(0, -e)
        for b, k in ((0, 0), (1, 2)):
            n = V.NOISE[b]**.5; T = q[k][:, 0].astype(float)*n; xx = (sx[k][0, 0]+tx[k][0, 0])*n-2*T[0]; yy = (sy[k][0, 0]+ty[k][0, 0])*n-2*T[0]; o = obs[b][y0-r:y0+r+1, x0-r:x0+r+1]; w = 1/np.sqrt(V.NOISE[b]+V.SLOPE[b]*np.maximum(o-V.SKY[b], 0)); M = np.stack([T[0], T[1], T[2], xx/e**2, yy/e**2, np.ones((13, 13))]); k_ = np.linalg.lstsq((M*w).reshape(6, -1).T, (o*w).ravel(), rcond=None)[0]; R[b].append((o-np.tensordot(k_, M, 1))/(k_[0]*T[0].max()))
    for b in (0, 1):
        A_ = np.array(R[b]); m = np.median(A_, 0)*100; er = 1.25*1.48*np.median(abs(A_-np.median(A_, 0)), 0)/len(A_)**.5*100; print(f"{nm} {'F435W F555W'.split()[b]}, {len(A_)} stars; error per pixel about {np.median(er):.2f}; row through the centre, x -5..5:", m[6, 1:12].round(2), "| mean of right minus left, 1-3 px:", ((m[4:9, 7:10].mean()-m[4:9, 3:6].mean())).round(2), flush=True)
