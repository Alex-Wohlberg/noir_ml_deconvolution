"""simlib.py: shared tools for the star-list check (avenue 1). Images in raw counts of the real frames.
Real and simulated images go through exactly the same functions."""
import json, os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ["RL_WORKERS"] = "1"
from pathlib import Path
import numpy as np
import scipy.fft as sf
from scipy.ndimage import gaussian_filter, maximum_filter, uniform_filter, median_filter, zoom
from scipy.spatial import cKDTree
HERE = Path(__file__).resolve().parent; CODE = HERE.parents[1]; sys.path.insert(0, str(CODE)); sys.dont_write_bytecode = True
os.chdir(CODE)                                   # rl_rival / starfield use relative PSF names
from rl_rival import D, FILES, RECIPE, rd, recipe_psf
CACHE = HERE/"cache"; BANDS = ("f435w", "f555w")
META = {b: json.loads((D/f"m32_fullj_sc_{b}/meta.json").read_text()) for b in BANDS}
A = {b: META[b]["normalization"]["scale_a"] for b in BANDS}
MED = {b: META[b]["normalization"]["observed_clipped_median"] for b in BANDS}      # raw level of the real frame
TGT = {b: META[b]["normalization"]["target_median"] for b in BANDS}                # the same level in network units
ZP = {b: META[b]["photometry"]["stmag_zp"]+2.5*np.log10(1279.) for b in BANDS}
SIG = {"f435w": 421/.745, "f555w": 881/.9224}    # raw flux of an isolated S/N = 1 star
CUTS = (60, 40, 30, 20, 15, 10, 7, 5); OFF = (-.046, .122)
to_raw = lambda x, b: (np.asarray(x, np.float64)-TGT[b])/A[b]+MED[b]               # network units -> raw counts of the real frame

def rl(b, p, n):
    """Lucy-Richardson, as rl_rival.rl (flat start) but float32; returns x."""
    b = np.maximum(b, 0).astype(np.float32); k = np.zeros(b.shape); h, w = p.shape; cy, cx = np.unravel_index(p.argmax(), p.shape); k[:h, :w] = p/p.sum()
    K = sf.rfft2(np.roll(k, (-cy, -cx), (0, 1)).astype(np.float32)); C = K.conj(); x = np.full_like(b, b.mean()); lo = np.float32(1e-6*b.mean())
    for _ in range(n):
        m = sf.irfft2(sf.rfft2(x)*K, b.shape); x = np.maximum(x*sf.irfft2(sf.rfft2(b/np.maximum(m, lo))*C, b.shape), 0)
    return x
def rival(im, band, psf=None, pad=32):
    return rl(np.pad(im, pad, mode="reflect"), recipe_psf(band) if psf is None else psf, FILES[band][4])[pad:-pad, pad:-pad].astype(np.float32)

def sky(im, B=64):
    n, m = im.shape[0]//B, im.shape[1]//B; s = median_filter(np.median(im.reshape(n, B, m, B).swapaxes(1, 2).reshape(n, m, -1), -1), 3)
    return zoom(np.pad(s, 1, mode="edge"), B, order=1, grid_mode=True, mode="nearest")[B:-B, B:-B].astype(np.float32)
def detect(im, other=None):
    """Local maxima of the lightly smoothed image; flux = 3x3 sum minus own local sky. `other` is measured at the same place."""
    z = im-sky(im); k = gaussian_filter(z, .7); pk = (k == maximum_filter(k, 3)) & (k > 0); pk[:5] = pk[-5:] = False; pk[:, :5] = pk[:, -5:] = False
    y, x = np.nonzero(pk); box = lambda q: (uniform_filter(q.astype(np.float64), 3)*9)[y, x]; f = box(z); g = f > 500; o = [x[g], y[g], f[g]]
    if other is not None: o.append(box(other-sky(other))[g])
    return np.stack(o, 1)

# the real frame: checkerboard of 512 px squares, "fit" and "check" halves
def half(x, y): return ((np.asarray(x)//512+np.asarray(y)//512) % 2).astype(int)   # 0 fit, 1 check
