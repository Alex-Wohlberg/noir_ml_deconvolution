"""Turning network output into star lists. A star's probability may be shared by several pixels that all point at the same place, so
the claims are first moved to where they point, on a half-pixel grid, and merged there."""
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, uniform_filter
from scipy.stats import norm
sp = lambda a: np.logaddexp(0, a)
def claims(z, sub=2, r=2):
    """z (9, H, W) -> list with positions (pixel index units), brightness (S/N = 1 units), probability and errors."""
    z = np.asarray(z, float); H, W = z.shape[1:]; p = 1/(1+np.exp(-z[0])); yy, xx = np.indices((H, W)); X, Y = xx+z[1], yy+z[2]; m = p > 1e-3; G = (H*sub, W*sub)
    iy, ix = np.clip(np.rint((Y[m]+.5)*sub-.5).astype(int), 0, G[0]-1), np.clip(np.rint((X[m]+.5)*sub-.5).astype(int), 0, G[1]-1); idx = iy*G[1]+ix; w = p[m]
    s1, s2 = .02+sp(z[6]), .02+sp(z[7]); acc = lambda q: np.bincount(idx, w*q, G[0]*G[1]).reshape(G); box = lambda a: (2*r+1)**2*uniform_filter(a, 2*r+1)      # +-1 px
    D = acc(np.ones(m.sum())); s = gaussian_filter(D, 1.); pk = np.nonzero((s >= maximum_filter(s, 5)) & (s > 2e-3)); P = box(D)[pk]
    col = [box(acc(q[m]))[pk]/P for q in (X, Y, z[3], z[4], s1, s2)]; return dict(p=np.c_[col[0], col[1]], av=col[2], ab=col[3], s1=col[4], s2=col[5], prob=np.minimum(P, 1), mass=D)
def dedupe(c, rad=1.):
    """Of any two entries closer than `rad` px keep the more probable; returns the kept list and the fraction removed."""
    from scipy.spatial import cKDTree
    keep = np.ones(len(c["prob"]), bool); pr = cKDTree(c["p"]).query_pairs(rad, output_type="ndarray")
    if len(pr): a, b = pr.T; lose = np.where(c["prob"][a] >= c["prob"][b], b, a); keep[lose] = False
    return {k: (v if k == "mass" else v[keep]) for k, v in c.items()}, 1-keep.mean()
def score_of(c, cut): return c["prob"]*norm.sf((np.arcsinh(cut)-c["av"])/c["s1"])             # chance that a star brighter than `cut` is here
def nearby(mass, p, sub=2, r=2):
    """Expected number of stars within ~1 px of given positions."""
    b = (2*r+1)**2*uniform_filter(mass, 2*r+1); i = [np.clip(np.rint((p[:, k]+.5)*sub-.5).astype(int), 0, mass.shape[1-k]-1) for k in (0, 1)]; return np.clip(b[i[1], i[0]], 0, 1)
def peaks(im, smooth=0.):
    """Ordinary list from an image: local maxima, sub-pixel centre (light-weighted 3x3), 3x3 brightness."""
    d = gaussian_filter(im, smooth) if smooth else im; pk = np.nonzero((d >= maximum_filter(d, 3)) & (d > 0)); y, x = pk; H, W = im.shape; q = np.clip(np.pad(im, 1), 0, None); S = [(i, j, q[y+1+i, x+1+j]) for i in (-1, 0, 1) for j in (-1, 0, 1)]; T = sum(a for *_, a in S)+1e-9
    return dict(p=np.c_[x+sum(j*a for _, j, a in S)/T, y+sum(i*a for i, _, a in S)/T], f=(9*uniform_filter(im, 3))[pk])
