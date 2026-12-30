"""check_baseline.py: does realscore.py reproduce the published numbers? hybrid/dev_frames12.txt, arm sm12 (new_1 + new_2, frames 1-2): 75.2 and 83.6; sm1: 75.6 and 83.9."""
import realscore as R, numpy as np
H, S = R.H, R.S
for arm, nets in (("sm12", (1, 2)), ("sm1", (1,))):
    R.raw = lambda s, nets=nets: np.mean([np.load(H.SM/f"sm_new_{r}_{s}.npy") for r in nets], 0).astype(float); T = {f: dict(np.load(S.D/f"m32_ast/ast{f}_stars.npz")) for f in (1, 2)}; C = {("n", f): R.cat(None, f, base={}) for f in (0, 1, 2)}; zp = S.zeros(C, "n", (1, 2), T); v = np.concatenate([T[f]["v"] for f in (1, 2)]); P = (v >= 22.5) & (v < 24)
    print(arm, {n: round(float(S.comp(S.score(C, "n", (1, 2), T, zp, "v", N), P)), 1) for n, N in R.LEN.items()}, flush=True)
