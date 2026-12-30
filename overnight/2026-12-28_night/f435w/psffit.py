"""PSF fitting (DAOPHOT style, photutils) on the OBSERVED F435W image. Gets the exact PSF and noise level: the best case for this method.
psffit.py FIELD OUT nsig sep bkg mode [tile numbers]"""
import os; os.environ["OMP_NUM_THREADS"] = "1"
from common import *
import warnings, time; warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor
from astropy.stats import sigma_clipped_stats as cs
from photutils.psf import IterativePSFPhotometry, ImagePSF, SourceGrouper
from photutils.detection import DAOStarFinder
from photutils.background import LocalBackground, MMMBackground, MedianBackground
from rl_rival import rd
import numpy as np
def model(o=4):
    p = rd(str(M/"psf_m32_v2_centred.fits")); p /= p.sum(); n = 64; q = np.zeros((n, n)); h, w = p.shape; r = min(h//2, 25); c = h//2; q[32-r:33+r, 32-r:33+r] = p[c-r:c+r+1, w//2-r:w//2+r+1]
    G = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(q))); B = np.zeros((n*o, n*o), complex); a = n*o//2-32; B[a:a+n, a:a+n] = G
    return ImagePSF(np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(B)).real)*o*o, oversampling=o, origin=(32*o, 32*o))
FS = int(os.environ.get("FS", 7))
MED = float(np.median(F["obs"][0]))
def noise(o): return np.sqrt(np.clip(1000+2.79*(gaussian_filter(o, 1)-MED), 400, None))      # F435W noise has no frequency cut-off
def fit(im, i, j, nsig, sep, bkg, mode, pad=12, size=128):
    P = im.shape[0]; r0, r1, c0, c1 = max(i-pad, 0), min(i+size+pad, P), max(j-pad, 0), min(j+size+pad, P); d = im[r0:r1, c0:c1]; e = noise(d); sky = cs(d, sigma=3, maxiters=10)[1]; s = np.median(e)
    lb = None if bkg == "global" else LocalBackground(8, 20, MMMBackground() if bkg == "mmm" else MedianBackground())
    ph = IterativePSFPhotometry(model(), (FS, FS), DAOStarFinder(nsig*s, 3.2, sharpness_range=(-9, 9), roundness_range=(-9, 9)), grouper=SourceGrouper(sep), aperture_radius=2.5, maxiters=3, mode=mode, local_bkg_estimator=lb, sub_shape=(25, 25), group_warning_threshold=10**6, xy_bounds=1.5)
    t = ph(d-(np.percentile(d, 5) if bkg == "low" else sky), error=e); x, y, f = [np.asarray(t[k], float) for k in ("x_fit", "y_fit", "flux_fit")]
    x, y = x+c0, y+r0; k = np.isfinite(f) & (f > 0) & (x >= j-.5) & (x < j+size-.5) & (y >= i-.5) & (y < i+size-.5); return np.c_[x, y, f][k]
def go(a): return fit(*a)
if __name__ == "__main__":
    fld, out, nsig, sep, bkg, mode = sys.argv[1:7]; im = np.load(PB/f"cache/{fld}.npz")["obs"][0].astype(float); T = TILES if len(sys.argv) < 8 else [TILES[int(q)] for q in sys.argv[7].split(",")]
    s = time.time()
    with ProcessPoolExecutor(int(os.environ.get("NP", 2))) as ex: c = np.concatenate(list(ex.map(go, [(im, i, j, float(nsig), float(sep), bkg, mode) for i, j in T])))
    np.save(H/f"cache/{out}.npy", c); print(out, len(T), "tiles", len(c), "stars", f"{time.time()-s:.0f} s", flush=True)
