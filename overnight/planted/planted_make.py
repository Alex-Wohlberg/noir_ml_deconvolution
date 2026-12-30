"""
planted_make.py SEED...   new planted-star frames (seeds 101-108) for judging the new-sky retrain. Never scored before that test.
Uses ast_make.py unchanged for positions, PSF, noise and tiles. Two differences:
 - colours: every star copies a random star of the same F555W (within 0.1 mag) from the NEW star list (overnight/sim/new). Frames 1-4 were too blue at 22-23
   and too uniform fainter than 23. Caution: the retrained network learns this same list, so it gets the colours it expects (oddly coloured stars: frame 91).
 - brightness: 4% at F555W 19-21 (does bright light come out right?), 10% at 21-22, the rest flat in 22-24.5
Refuses to overwrite a frame.
"""
import sys
from pathlib import Path
import numpy as np
H = Path("/home/alex/noir_ml/mycode"); sys.path.insert(0, str(H)); import ast_make as A
L = np.load(H/"overnight/sim/new/m32_starlist_v2.npy"); LC, LV = L[:, 0]-L[:, 1], L[:, 1]
def colours(v, rng): return np.clip([LC[rng.choice(np.flatnonzero(abs(LV-m) < .1))] for m in v], -.6, 1.6)
class Rng:
    """ast_make draws magnitudes as where(random < 1/7, uniform(21, 22), uniform(22, 25)); hand it the new mix at that point, everything else is the plain generator."""
    def __init__(self, r): self.r = r; self.n = 0
    def __getattr__(self, k): return getattr(self.r, k)
    def random(self, n): return np.zeros(n)                                      # always take the first branch ...
    def uniform(self, a, b, n):
        if (a, b) == (21, 22): u = self.r.random(n); self.n += 1; return np.where(u < .04, self.r.uniform(19, 21, n), np.where(u < .14, self.r.uniform(21, 22, n), self.r.uniform(22, 24.5, n)))
        return self.r.uniform(a, b, n)
if __name__ == "__main__":
    plain = np.random.default_rng; A.colours = colours
    for s in map(int, sys.argv[1:]):
        if not 101 <= s <= 108: raise SystemExit("seeds 101-108 only")
        if any((A.OUT/f"ast{s}_{q}").exists() for q in ("f435w.fits", "f555w.fits", "stars.npz")) or any((A.D/f"m32_fullj_sc_ast{s}_{b}").exists() for b in A.BANDS): print(f"ast{s} exists, left alone"); continue
        g = {}
        A.np.random.default_rng = lambda k: g.setdefault("r", Rng(plain(k)))
        try: A.make(s)
        finally: A.np.random.default_rng = plain
        assert g["r"].n == 1; t = np.load(A.OUT/f"ast{s}_stars.npz"); print(f"  F555W {t['v'].min():.2f}-{t['v'].max():.2f}; 19-21: {(t['v'] < 21).sum()}, 22.5-24: {((t['v'] >= 22.5) & (t['v'] < 24)).sum()}; median colour 22-23 {np.median((t['b']-t['v'])[(t['v'] >= 22) & (t['v'] < 23)]):.2f}")
