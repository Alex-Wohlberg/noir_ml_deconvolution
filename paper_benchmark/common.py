import os, sys; from pathlib import Path
H = Path(__file__).resolve().parent; M = H.parent; sys.path[:0] = [str(M), str(M/"overnight/solver")]; os.chdir(M)
import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter, gaussian_filter
from scipy.spatial import cKDTree
F = dict(np.load(H/"cache/field.npz")); P = 1024; ZP = 32.879435; SIG1 = 881.                       # network flux of an isolated S/N = 1 star in F555W
TILES = [(i, j) for a, i in enumerate(range(0, P, 128)) for c, j in enumerate(range(0, P, 128)) if (a+c) % 2 == 0]     # 32 of 64 tiles, checkerboard
def inside(x, y, e=4):
    """in a solved tile, at least e px from its edge"""
    i, j = np.round(y).astype(int), np.round(x).astype(int); ok = (i >= 0) & (i < P) & (j >= 0) & (j < P) & ((i//128+j//128) % 2 == 0)
    return ok & (i % 128 >= e) & (i % 128 < 128-e) & (j % 128 >= e) & (j % 128 < 128-e)
