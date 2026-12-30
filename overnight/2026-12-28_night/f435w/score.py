from common import *
mad = lambda a: 1.4826*np.median(abs(a-np.median(a))) if len(a) else np.nan
R = 1.5; BINS = np.arange(19, 25.01, .5)
def truth(f): k = inside(f["x"], f["y"]) & (f["b"] < 26.5); o = np.argsort(f["b"][k]); return f["x"][k][o], f["y"][k][o], f["b"][k][o]
def image_cat(im):
    """stars in a deconvolved image: maxima after 0.7 px smoothing, sub-pixel centre, 5x5 light minus the image's own sky (per tile)"""
    from benchmark_eval import sky_stats
    out = []
    for i, j in TILES:
        t = im[i:i+128, j:j+128]; t = t-sky_stats(t)[0]; g = gaussian_filter(t, .7); k = (g >= maximum_filter(g, 3)) & (g > 0); k[:4] = k[-4:] = k[:, :4] = k[:, -4:] = False; y, x = np.nonzero(k)
        w = lambda d, e: np.maximum(t[y+d, x+e], 0); s = sum(w(d, e) for d in (-1, 0, 1) for e in (-1, 0, 1))+1e-9; f = 9*uniform_filter(t, 3)[y, x]
        out.append(np.c_[x+j+sum(e*w(d, e) for d in (-1, 0, 1) for e in (-1, 1))/s, y+i+sum(d*w(d, e) for d in (-1, 1) for e in (-1, 0, 1))/s, f])
    return np.concatenate(out)
def match(tx, ty, tv, c, m, shift=(0, 0)):
    """one-to-one, brightest true star first, nearest unused source within R and 1 mag; index or -1"""
    T = cKDTree(c); d, j = T.query(np.c_[tx+shift[0], ty+shift[1]], k=min(6, len(c)), distance_upper_bound=R); used = np.zeros(len(c)+1, bool); used[-1] = True; mm = np.r_[m, 99.]; out = np.full(len(tx), -1)
    for a in range(len(tx)):
        for q in j[a]:
            if not used[q] and abs(mm[q]-tv[a]) < 1: used[q] = True; out[a] = q; break
    return out
def evaluate(cat, T, n=None, vmax=None, zp=None):
    """cat (x, y, flux) -> cut to the n brightest (or to magnitude vmax after the zero point)"""
    tx, ty, tv = T; c = cat[inside(cat[:, 0], cat[:, 1]) & (cat[:, 2] > 0)]; m = ZP-2.5*np.log10(c[:, 2])
    if zp is None: j = match(tx, ty, tv, c[:, :2], m); g = (j >= 0) & (tv > 19.5) & (tv < 22); zp = np.median(m[j[g]]-tv[g])
    m = m-zp; o = np.argsort(m); k = o[:n] if n else o[m[o] < vmax]; c, m = c[k], m[k]; j = match(tx, ty, tv, c[:, :2], m)
    fl = np.mean([match(tx, ty, tv, c[:, :2], m, s) >= 0 for s in ((7, 5), (-6, 8), (9, -7))], 0); return dict(j=j, m=m, c=c, zp=zp, fl=fl, real=len(np.unique(j[j >= 0])), n=len(c), dm=np.where(j >= 0, m[j]-tv, np.nan))
def comp(r, q): f = r["fl"][q].mean(); return ((r["j"][q] >= 0).mean()-f)/(1-f)
