"""second opinion on figure.py's main numbers, sharing only the star lists: astropy mutual-nearest matching at 1 px (the project's usual radius), no one-to-one trick, own zero point"""
import numpy as np; from pathlib import Path; from astropy.coordinates import SkyCoord; import astropy.units as u
H = Path(__file__).resolve().parent; f = np.load(H/"cache/field.npz"); c = np.load(H/"cache/cats.npz"); A = lambda x, y: SkyCoord(x*u.arcsec, y*u.arcsec)
def ok(x, y): i, j = np.rint(y).astype(int), np.rint(x).astype(int); return ((i//128+j//128) % 2 == 0) & (i % 128 > 3) & (i % 128 < 124) & (j % 128 > 3) & (j % 128 < 124) & (i >= 0) & (j >= 0) & (i < 1024) & (j < 1024)
k = ok(f["x"], f["y"]) & (f["v"] < 25); X, Y, V = f["x"][k], f["y"][k], f["v"][k]; nm = lambda a: 1.4826*np.median(abs(a-np.median(a)))
for rad in (1., 1.5):
    for n in c.files:
        q = c[n]; q = q[ok(q[:, 0], q[:, 1]) & (q[:, 2] > 0)]; m = -2.5*np.log10(q[:, 2]); b = V < 21.5; j, s, _ = A(X[b], Y[b]).match_to_catalog_sky(A(q[:, 0], q[:, 1])); z = np.median((m[j]-V[b])[s.arcsec < 1]); m = m-z
        g = m < 24.5; q, m = q[g], m[g]; ti, sep, _ = A(X, Y).match_to_catalog_sky(A(q[:, 0], q[:, 1])); hit = (sep.arcsec < rad) & (abs(m[ti]-V) < 1); d = m[ti]-V
        print(f"{rad} px {n:7s} "+"  ".join(f"{a}-{e}: {hit[w].mean():.3f} / {nm(d[w & hit]):.3f}" for a, e in ((20, 21), (21, 22), (22, 23), (23, 23.5), (23.5, 24)) for w in [(V >= a) & (V < e)]))
