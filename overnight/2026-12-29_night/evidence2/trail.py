"""trail.py [half]: the part of the PSF that depends on a star's brightness (psf2d_trail.npz), from ~2600 fairly isolated stars of S/N 20-800 of the clean frame (resid20.py: residuals after the 2-D correction and the registration map).
Per pixel: residual = a + b t + c t^2, t = log2(S/N / 60), weighted, outliers left out. Of b and c only the part that is odd under a half turn is kept: a trail or shift is odd, whereas unresolved companions, which are more
harmful to faint stars, broaden the mean image evenly and must not be taken for PSF. Wiener-smoothed with the power two halves of the stars have in common, tapered.   half: made from half A, seen on half B."""
import sys, numpy as np, evidence as V; from pathlib import Path
HERE = Path(V.__file__).resolve().parent; z = np.load(HERE/"work/resid20.npz"); E, S, s = z["E"].astype(float), z["S"], z["s"]; r = 15; yy, xx = np.mgrid[-r:r+1, -r:r+1]; TAP = np.clip((11-np.hypot(yy, xx))/4, 0, 1); TAP = .5-.5*np.cos(np.pi*TAP); tt = lambda q: np.log2(np.clip(q, 22, 400)/60); LO = np.array([0, 25, 32, 42, 55, 75, 105, 150, 220, 320]); MID = np.array([22, 28, 37, 48, 64, 89, 126, 182, 265, 400]); odd = lambda a: (a-a[..., ::-1, ::-1])/2
def fit(ids):
    """-> (3, 2, 31, 31)"""
    t = tt(s[ids]); M = np.stack([np.ones_like(t), t, t*t], 1); out = np.zeros((3, 2, 31, 31))
    for b in (0, 1):
        w = 1/(S[ids, b]**2+.003**2)[:, None]; e = E[ids, b].reshape(len(ids), -1); c = np.zeros((3, 961))
        for _ in range(3): q = e-M@c; sc = 1.48*np.median(abs(q)*w**.5, 0); g = w*(abs(q)*w**.5 < 4*sc if _ else 1); A = np.einsum("ni,nj,np->pij", M, M, g); c = np.linalg.solve(A, np.einsum("ni,np->pi", M, g*e)[..., None])[..., 0].T
        out[:, b] = c.reshape(3, 31, 31)
    return out
def make(ids):
    a, b, m = fit(ids[::2]), fit(ids[1::2]), fit(ids); k = np.hypot(np.fft.fftfreq(31)[:, None], np.fft.fftfreq(31)[None]); o = np.zeros_like(m)
    for i in range(3):
        for f in (0, 1):
            pre = odd if i else (lambda q: q); A, B, F = (np.fft.fft2(pre(q[i, f])*TAP) for q in (a, b, m)); W = np.zeros((31, 31))
            for lo in np.arange(0, .72, .1): q = (k >= lo) & (k < lo+.1); W[q] = np.clip((A*B.conj()).real[q].mean()/(abs(F)**2)[q].mean(), 0, 1)
            o[i, f] = np.fft.ifft2(F*W).real*TAP
    return o
def image(o, q): t = tt(q); return o[0]+o[1]*t+o[2]*t*t
rng = np.random.default_rng(0); h = rng.permutation(len(s)) % 2
def show(nm, o, ids):
    for b in (0, 1):
        pk = V.PSF[b].max(); t = []
        for lo, hi in ((20, 30), (30, 45), (45, 70), (70, 120), (120, 250), (250, 800)):
            i = ids[(s[ids] >= lo) & (s[ids] < hi)]; e = E[i, b]-np.stack([image(o, q)[b] for q in s[i]]); d = (e[:, 14:17, 16:19].mean((1, 2))-e[:, 14:17, 12:15].mean((1, 2)))/pk*100; t.append(f"{np.median(d):+.2f}+-{1.85*np.median(abs(d-np.median(d)))/len(i)**.5:.2f}")
        print(f"{nm} {'F435W F555W'.split()[b]} right-left, % of peak, S/N 20-30, 30-45, 45-70, 70-120, 120-250, 250+: "+"  ".join(t))
A, B, al = np.flatnonzero(h == 0), np.flatnonzero(h == 1), np.arange(len(s)); show("half B, before", 0*fit(A[:50]), B); show("half B, with half A's correction", make(A), B)
o = make(al); D = np.load(HERE/"psf2d_real_all.npz")["D"].copy(); D[:, 16:47, 16:47] += o[0]; C = np.zeros((len(LO), 2, 63, 63))
for i, m in enumerate(MID): C[i, :, 16:47, 16:47] = image(o, m)-o[0]
np.savez(HERE/"psf2d_trail.npz", D=D, C=C, lo=LO); g = lambda q: ((q*xx).sum((-1, -2))).round(3); print("shift of the centre in x (px) by class, F435W", g(C[:, 0, 16:47, 16:47]), "F555W", g(C[:, 1, 16:47, 16:47]))
