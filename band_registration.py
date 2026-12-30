"""
band_registration.py

Do the two REAL frames register well enough to share positions across bands?
Centroids the same bright isolated stars in both observed frames and reports the
F435W - F555W offset and its scatter; the sim (perfect registration by
construction) is the control for centroiding noise.

Usage: python band_registration.py
"""
import numpy as np
from astropy.io import fits
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree
D = "/home/alex/noir_ml/global/ml-decon/data/"
def cen(im, y, x, r=2):
    s = im[y-r:y+r+1, x-r:x+r+1]; s = s - s.min(); g = np.arange(-r, r+1)
    return y+(s.sum(1)*g).sum()/s.sum(), x+(s.sum(0)*g).sum()/s.sum()
for name, B, V in [("REAL", D+"m32_l160/m32b_phase_v2ef.fits", D+"m32_l640/m32v_phase_v2ef.fits"),
                   ("SIM", D+"m32_sim/sim_f435w_conv.fits", D+"m32_sim/sim_f555w_conv.fits")]:
    b, v = [np.nan_to_num(fits.getdata(f).astype(float))[:2048, :2048] for f in (B, V)]
    def pk(i, q=99.3):
        y, x = np.where((i == maximum_filter(i, 9)) & (i > np.percentile(i, q)))
        m = (y > 8) & (y < 2039) & (x > 8) & (x < 2039); return y[m], x[m]
    yb, xb = pk(b); yv, xv = pk(v)
    d, j = cKDTree(np.c_[yv, xv]).query(np.c_[yb, xb]); ok = d < 2.5
    A = np.array([cen(b, *p) for p in zip(yb[ok], xb[ok])]); C = np.array([cen(v, *p) for p in zip(yv[j[ok]], xv[j[ok]])])
    q = A - C; md = np.median(q, 0); sc = 1.4826*np.median(abs(q-md), 0)
    print(f"{name}: n={ok.sum()} offset dy {md[0]:+.3f} dx {md[1]:+.3f} px, scatter {sc[0]:.3f} {sc[1]:.3f}")
    for lab, m in [("top", A[:,0]<1024), ("bottom", A[:,0]>=1024), ("left", A[:,1]<1024), ("right", A[:,1]>=1024)]:
        print(f"    {lab:7s} dy {np.median(q[m,0]):+.3f} dx {np.median(q[m,1]):+.3f}")
