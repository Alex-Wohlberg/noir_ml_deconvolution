"""rival.py: Lucy-Richardson (simlib.rival, both filters) on the clean frame and frames 131-134 -> small/rl_{s}_{b}.npy"""
import sys; sys.dont_write_bytecode = True; sys.path[:0] = ["/home/alex/noir_ml/mycode/overnight/sim", "/home/alex/noir_ml/mycode"]
from simlib import *; import time; HERE = Path("/home/alex/noir_ml/mycode/overnight/2026-12-29_night/confirm")
for b in BANDS:
    for s in (0, 131, 132, 133, 134):
        f = HERE/f"small/rl_{s}_{b}.npy"
        if f.exists(): continue
        t = time.time(); x = rival(rd(FILES[b][0] if s == 0 else HERE/f"frames/ast{s}_{b}.fits"), b); np.save(f, x); print(b, s, f"{time.time()-t:.0f} s", flush=True)
        if s == 0: q = np.load(CODE/f"rl_out/rl_{b}.npy"); print("   clean frame against rl_out: largest difference", abs(q-x).max(), "of", q.max(), flush=True)
