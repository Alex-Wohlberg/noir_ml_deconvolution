"""Residual maps: what the observed frame still asks for after each method's image is blurred back.
d = matched filter of (observed - PSF*image): the flux correction a lone star at that pixel would need."""
from catlib import *
from scipy.ndimage import median_filter, zoom
def bg(r, n=32):
    s = np.median(r.reshape(2048//n, n, 2048//n, n).swapaxes(1, 2).reshape(2048//n, 2048//n, -1), -1); s = median_filter(s, 3)
    return zoom(np.pad(s, 1, mode="edge"), n, order=1, grid_mode=True, mode="nearest")[n:-n, n:-n]
def resid(m, s, b):
    f = CACHE/f"d_{m}_{s or 0}_{b}.npy"
    if not f.exists():
        K = otf(kernel(m, b)); im = recon(m, s, b).astype(float); r = observed(s, b)-np.fft.irfft2(np.fft.rfft2(im)*K, (2048, 2048)); r -= bg(r)
        p2 = (abs(np.fft.irfft2(K, (2048, 2048)))**2).sum(); d = np.fft.irfft2(np.fft.rfft2(r)*K.conj(), (2048, 2048))/p2
        np.save(f, d.astype(np.float32)); print(m, s, b, "resid std", round(float(r.std()), 1), "clipped", round(1.4826*float(np.median(abs(r-np.median(r)))), 1), "d std", round(float(1.4826*np.median(abs(d))), 1), flush=True)
    return np.load(f)
if __name__ == "__main__":
    n = noise(); print("median isolated-star flux error", {b: round(float(np.median(n[b])), 1) for b in BANDS})
    for m in ("rival", "avg4"):
        for s in (0,)+DEV:
            for b in BANDS: resid(m, s, b)
    from scipy.ndimage import map_coordinates as mc
    T = truth(DEV)
    for m in ("rival", "avg4"):
        for b, k in ((V, "fv"), (B, "fb")):
            d = np.concatenate([mc(resid(m, s, b), [stars(s)["y"], stars(s)["x"]], order=1) for s in DEV]); f5 = np.concatenate([(25*tfilt(lambda q: uniform_filter(q, 5), image(m, s, b))-25*tfilt(lambda q: uniform_filter(q, 5), image(m, 0, b)))[np.round(stars(s)["y"]).astype(int), np.round(stars(s)["x"]).astype(int)] for s in DEV]); f3 = np.concatenate([(box(image(m, s, b))-box(image(m, 0, b)))[np.round(stars(s)["y"]).astype(int), np.round(stars(s)["x"]).astype(int)] for s in DEV]); d0 = np.concatenate([mc(resid(m, 0, b), [stars(s)["y"], stars(s)["x"]], order=1) for s in DEV])
            for lo in np.arange(21, 25, .5): g = (T["v"] >= lo) & (T["v"] < lo+.5); t = T[k][g]; print(m, b, lo, "true %6.0f | image change 3x3/true %.3f+-%.3f  5x5 %.3f+-%.3f | resid change/true %.3f+-%.3f"%(np.median(t), *[q for a in (f3[g]/t, f5[g]/t, (d-d0)[g]/t) for q in (np.median(a), mad(a))]))
