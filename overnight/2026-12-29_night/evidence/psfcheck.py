"""psfcheck.py: does the PSF fit real, fairly isolated bright stars? Per filter: position offset, extra blur (Laplacian coefficient) from a linear fit in 13 px boxes, real clean frame and simulated field."""
import numpy as np, evidence as V, realscore as R; from scipy.spatial import cKDTree
F = np.load(V.MY/"paper_benchmark/cache/field.npz")
for nm, obs, f in (("real", R.observed(0), "work/real_e0_0.npz"), ("sim", F["obs"].astype(float), "work/cat_T3.npz")):
    c = np.load(R.W/f.split("/")[1]); a = c["added"]; sn = c["f"][:, 1]/881; p = c["start"][~a]; s = c["net"][~a, 1]/881; H = obs.shape[-1]; r = 6; t = cKDTree(p); L = t.query_ball_point(p, 8); g = [i for i in np.flatnonzero((s > 80) & (s < 600)) if np.all((p[i] > 12) & (p[i] < H-13)) and sum(s[k] for k in L[i] if k != i) < .15*s[i]]; out = {0: [], 1: []}; st = {0: 0, 1: 0}
    for i in g:
        x0, y0 = np.rint(p[i]).astype(int); q = V.stamps(np.array([p[i, 0]-x0+r]), np.array([p[i, 1]-y0+r]), 13, 13, (1e-9, None))
        for b, T in ((0, q[0]), (1, q[2])):
            T = T[:, 0].astype(float)*V.NOISE[b]**.5
            e = .25; sh = lambda dx, dy: V.stamps(np.array([p[i, 0]-x0+r+dx]), np.array([p[i, 1]-y0+r+dy]), 13, 13, (1e-9, None))[0 if b == 0 else 2][0, 0]*V.NOISE[b]**.5
            cen, xx, yy = T[0], (sh(e, 0)+sh(-e, 0)-2*T[0])/e**2, (sh(0, e)+sh(0, -e)-2*T[0])/e**2; o = obs[b][y0-r:y0+r+1, x0-r:x0+r+1]; w = 1/np.sqrt(V.NOISE[b]+V.SLOPE[b]*np.maximum(o-V.SKY[b], 0)); M = np.stack([cen, T[1], T[2], xx, yy, np.ones((13, 13))])*w; k = np.linalg.lstsq(M.reshape(6, -1).T, (o*w).ravel(), rcond=None)[0]; out[b].append(np.r_[k[1:5]/k[0], k[0]])
    o = {b: np.array(out[b]) for b in (0, 1)}; print(nm, len(g), "stars"); m = lambda z: f"{np.median(z):+.3f}+-{1.25*1.48*np.median(abs(z-np.median(z)))/len(z)**.5:.3f} (scatter {1.48*np.median(abs(z-np.median(z))):.2f})"
    print("   F435W minus F555W position: x", m(o[0][:, 0]-o[1][:, 0]), "y", m(o[0][:, 1]-o[1][:, 1]), "\n   extra variance of the PSF in px^2 (xx, yy): F435W", m(2*o[0][:, 2]), m(2*o[0][:, 3]), " F555W", m(2*o[1][:, 2]), m(2*o[1][:, 3]), flush=True)
