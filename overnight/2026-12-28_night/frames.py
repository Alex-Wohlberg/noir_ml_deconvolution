"""frames.py make|rival SEED...   planted frames 111-118 made exactly like 101-108 (overnight/planted/planted_make.py), but written HERE, not into ml-decon."""
import sys; from pathlib import Path; import numpy as np
H = Path(__file__).resolve().parent; F = H/"frames"; sys.path[:0] = [str(H.parent/"planted"), str(H.parents[1])]; sys.dont_write_bytecode = True
import planted_make as P, rl_rival as R; A = P.A
for s in map(int, sys.argv[2:]):
    assert 111 <= s <= 118
    if sys.argv[1] == "make":
        if (F/f"ast{s}_stars.npz").exists(): print(s, "exists"); continue
        plain = np.random.default_rng; g = {}; A.D = F/"data"; A.OUT = F; A.colours = P.colours; A.shutil.copy = lambda a, b: None; A.np.random.default_rng = lambda k: g.setdefault("r", P.Rng(plain(k)))
        try: A.make(s)
        finally: A.np.random.default_rng = plain
        assert g["r"].n == 1
    else:
        for b in A.BANDS:
            if not (F/f"rl_ast{s}_{b}.npy").exists(): R.run(b, F/f"ast{s}_{b}.fits", F/f"rl_ast{s}_{b}.npy")
