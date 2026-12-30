"""score.py: criteria a-e, one function each, the same code for real and simulated frames."""
from simlib import *
from astropy.io import fits
import starfield as S0
MF = (5, 7, 10, 15, 20, 30, 40, 60)
def counts(cat, band, mask=None):
    return np.array([(cat[:, 2] > k*SIG[band]).sum() if mask is None else ((cat[:, 2] > k*SIG[band]) & mask).sum() for k in CUTS], float)
def mf_filter(band, n):
    p = np.nan_to_num(fits.getdata(CODE/S0.PSFS[BANDS.index(band)]).astype(float)).squeeze(); p /= p.sum(); q = np.zeros((n, n)); h, w = p.shape; c = min(h//2, 20)
    q[:2*c+1, :2*c+1] = p[h//2-c:h//2+c+1, w//2-c:w//2+c+1]; F = np.fft.fft2(np.roll(q, (-c, -c), (0, 1))); k = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.fftfreq(n)[None])
    K = np.conj(F)*(1-np.exp(-2*(np.pi*4*k)**2)); i = BANDS.index(band); s1 = S0.NOISE[i]**.5/A[band]*np.sqrt((abs(K)**2*((k < S0.VCUT) if i else 1)).mean()); return K, s1
def mf_peaks(im, band):
    """x, y, height (sigma) of peaks in the observed image after a PSF-minus-ring filter."""
    n = len(im); K, s1 = mf_filter(band, n); z = np.fft.ifft2(np.fft.fft2(im-np.median(im))*K).real/s1; pk = (z >= maximum_filter(z, 3)) & (z > 4)
    pk[:8] = pk[-8:] = False; pk[:, :8] = pk[:, -8:] = False; y, x = np.nonzero(pk); return np.c_[x, y, z[y, x]]
tiles = lambda im, n=64: im.reshape(len(im)//n, n, -1, n).swapaxes(1, 2).reshape(-1, n, n)
psd = S0.psd
RINGS = np.arange(.02, .52, .05)+.025
PCT = (1, 5, 16, 50, 84, 95, 99, 99.9)
def recover(pcat, ccat, st, cut, r=1., dm=1.):
    """Planted-star test: recovered, chance (clean image), brightness error; zero point from planted stars brighter than 22."""
    f = pcat[pcat[:, 2] > cut*SIG["f555w"]]; c = ccat[ccat[:, 2] > cut*SIG["f555w"]]; m = lambda q: ZP["f555w"]-2.5*np.log10(q[:, 2]); g = st[:, 2] < 22
    d, j = cKDTree(f[:, :2]).query(st[:, :2]); e = m(f)[j]-st[:, 2]; z = np.median(e[g & (d <= 1)]); hit = (d <= r) & (abs(e-z) < dm)
    d0, j0 = cKDTree(c[:, :2]).query(st[:, :2]); fl = (d0 <= r) & (abs(m(c)[j0]-z-st[:, 2]) < dm); return hit, fl, np.where(hit, e-z, np.nan), z
def ast_table(sets, cut):
    """sets: list of (planted catalogue, clean catalogue, stars). Rows: mag bin, n, completeness, error, scatter, bias."""
    q = [recover(p, c, s, cut) for p, c, s in sets]; h, f, e = (np.concatenate([t[i] for t in q]) for i in range(3)); v = np.concatenate([s[:, 2] for *_, s in sets]); out = []
    for lo in (21, 22, 22.5, 23, 23.5, 24):
        k = (v >= lo) & (v < lo+(1 if lo == 21 else .5)); a, b = h[k].mean(), f[k].mean(); x = e[k & h]; med = np.median(x); s = 1.4826*np.median(abs(x-med)); out.append((lo, k.sum(), (a-b)/(1-b), (a*(1-a)/k.sum())**.5/(1-b), s, 1.17*s/len(x)**.5, med))
    return np.array(out)
def real_ast():
    f = CACHE/"real_cats.npz"
    if not f.exists():
        sv = {}; im = {}
        for s in ("", 1, 2, 3, 4):
            r = {b: np.load(CODE/f"rl_out/{'ast'+str(s) if s else 'rl'}_{b}.npy") for b in BANDS}; sv[f"v{s}"] = detect(r["f555w"], r["f435w"]); sv[f"b{s}"] = detect(r["f435w"], r["f555w"])
            if s: t = np.load(D/f"m32_ast/ast{s}_stars.npz"); sv[f"t{s}"] = np.c_[t["x"], t["y"], t["v"], t["b"]]
        for b in BANDS: sv["mf_"+b] = mf_peaks(rd(FILES[b][0]), b)
        np.savez(f, **sv)
    return dict(np.load(f))
