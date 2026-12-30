"""F435W copy of paper_benchmark/common.py (same field, same tiles). Nothing in paper_benchmark is written."""
import os, sys; from pathlib import Path
H = Path(__file__).resolve().parent; M = Path("/home/alex/noir_ml/mycode"); PB = M/"paper_benchmark"; sys.dont_write_bytecode = True; sys.path[:0] = [str(M), str(M/"overnight/solver")]; os.chdir(M)
import numpy as np, importlib.util
from scipy.ndimage import maximum_filter, uniform_filter, gaussian_filter
from scipy.spatial import cKDTree
_s = importlib.util.spec_from_file_location("sf2c", M/"overnight/retrain/starfield.py"); SF = importlib.util.module_from_spec(_s); _s.loader.exec_module(SF)
F = dict(np.load(PB/"cache/field.npz")); P = 1024; ZPV, SIGV = 32.879435, 881.; ZP = float(SF.ZP[0]+2.5*np.log10(SF.SCALE[0]*SF.EXPT)); SIG1 = 421.; PSF = "psf_m32_v2_centred.fits"
TILES = [(i, j) for a, i in enumerate(range(0, P, 128)) for c, j in enumerate(range(0, P, 128)) if (a+c) % 2 == 0]
def inside(x, y, e=4):
    i, j = np.round(y).astype(int), np.round(x).astype(int); ok = (i >= 0) & (i < P) & (j >= 0) & (j < P) & ((i//128+j//128) % 2 == 0)
    return ok & (i % 128 >= e) & (i % 128 < 128-e) & (j % 128 >= e) & (j % 128 < 128-e)
