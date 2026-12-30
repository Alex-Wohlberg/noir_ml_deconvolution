"""paired.py   differences this work - other method on equal lists (F435W), error from resampling the 32 tiles together (paired)."""
from score import *
c = np.load(H/"cache/cats.npz"); T = truth(F); x, y, v = T; n = min(int(inside(a[:, 0], a[:, 1]).sum()) for a in c.values()); R_ = {k: evaluate(c[k], T, n=n) for k in c}
tid = {t: i for i, t in enumerate(TILES)}; t = np.array([tid[int(round(b))//128*128, int(round(a))//128*128] for a, b in zip(x, y)]); per = [np.flatnonzero(t == i) for i in range(32)]; g = np.random.default_rng(0); D = [np.concatenate([per[i] for i in g.integers(0, 32, 32)]) for _ in range(300)]
for lo, hi in ((22, 23.71), (22, 23), (23, 23.5), (23.5, 24), (24, 24.5)):
    q = (v >= lo) & (v < hi); print(f"F435W {lo}-{hi} n{q.sum()}, {n} brightest each: "+"  ".join(f"minus {k} {100*(comp(R_['ours'], q)-comp(R_[k], q)):+.1f}+-{100*np.std([comp(R_['ours'], d[q[d]])-comp(R_[k], d[q[d]]) for d in D]):.1f}" for k in ("rival", "psffit")))
