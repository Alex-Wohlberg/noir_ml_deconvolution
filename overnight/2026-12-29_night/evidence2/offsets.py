"""offsets.py: does the F435W-F555W registration vary over the real frame? Position of ~2500 bright, fairly isolated stars fitted in each filter alone (raw image, corrected PSF), offsets averaged in cells; split halves give the error."""
import numpy as np, evidence as V, realscore as R; from scipy.spatial import cKDTree
KEY = (1e-9, "psf2d_real_all.npz")
def offsets(obs, net, key=KEY, smin=40):
    p, f = V.peaks(net); s = f[:, 1]/881; H = obs.shape[-1]; L = cKDTree(p).query_ball_point(p, 7); r = 5; g = [i for i in np.flatnonzero((s > smin) & (s < 800)) if np.all((p[i] > 12) & (p[i] < H-13)) and sum(s[q] for q in L[i] if q != i) < .2*s[i]]; out = []
    for i in g:
        x0, y0 = np.rint(p[i]).astype(int); o = obs[:, y0-r:y0+r+1, x0-r:x0+r+1]; q = []
        for b, k in ((0, 0), (1, 2)):
            x, y = p[i, 0]-x0+r, p[i, 1]-y0+r
            for _ in range(4):
                T = V.stamps(np.array([x]), np.array([y]), 11, 11, key)[k][:, 0].astype(float)*V.NOISE[b]**.5; w = 1/np.sqrt(V.NOISE[b]+V.SLOPE[b]*np.maximum(o[b]-V.SKY[b], 0)); M = np.concatenate([T, np.ones((1, 11, 11))])*w; c = np.linalg.lstsq(M.reshape(4, -1).T, (o[b]*w).ravel(), rcond=None)[0]; x, y = x+np.clip(c[1]/c[0], -.5, .5), y+np.clip(c[2]/c[0], -.5, .5)
            q += [x, y]
        out.append((q[0]-q[2], q[1]-q[3]))
    return p[g], np.array(out), s[g]
def smooth(p, d, s, q, scale):
    """offset at places q: Gaussian-weighted mean of the stars, outliers clipped, bright stars count more"""
    w0 = 1/(.05**2+(1.6/s)**2); o = np.zeros((len(q), 2)); d = d.copy(); m = np.median(d, 0); g = (abs(d-m) < .35).all(1); p, d, w0 = p[g], d[g], w0[g]
    for k in range(0, len(q), 2000): r2 = ((q[k:k+2000, None]-p[None])**2).sum(-1); w = np.exp(-.5*r2/scale**2)*w0+1e-12*w0; o[k:k+2000] = w@d/w.sum(1)[:, None]
    return o
if __name__ == "__main__":
    net = R.netmap(0)*np.array(R.SC)[:, None, None]; p, d, s = offsets(R.observed(0), net, smin=25); h = np.random.default_rng(0).permutation(len(p)) % 2; ok = (abs(d-np.median(d, 0)) < .35).all(1); print(len(p), "stars")
    T = h == 1; A = (h == 0) & ok; B = T & ok; sc = lambda e: (1.48*np.median(abs(e-np.median(e, 0)), 0)).round(4)
    print("scatter in half B with no map", sc(d[B]), "mean square", (d[B]**2).mean(0).round(5))
    for scale in (30, 45, 60, 80, 110, 150, 220, 400): e = d[B]-smooth(p[A], d[A], s[A], p[B], scale); print(f"map from half A, smoothing {scale} px: scatter", sc(e), "mean square", (e**2).mean(0).round(5))
    np.savez(R.W/"offsets.npz", p=p, d=d, s=s)
