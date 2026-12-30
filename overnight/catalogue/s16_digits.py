"""Exact margins behind the pass, with a bootstrap over 160 px sky cells, and all four frames together (frames 1-2 were used for choosing, so that sum is optimistic)."""
from improved_catalogue import *
rng = np.random.default_rng(5); K = ("rival", "R1", "avg4", "A"); O = {}
for S in ((1, 2), (3, 4)):
    sets = {k: {s: catalogue(s, k) for s in (0,)+S} for k in K}
    for name, n in (("V", 30471), ("both", 17527), ("V", 48585), ("both", 26542)):
        for rad in (1., 1.5): O[S, name, n, rad] = {k: score(sets[k], S, name, n, rad) for k in K}
def boot(d, a, b, S):
    T = truth(S); g = (T["v"] >= 22.5) & (T["v"] < 24); cell = (T["x"]//160).astype(int)*100+(T["y"]//160).astype(int); u, inv = np.unique(cell[g], return_inverse=True); h = lambda o: (o[0][g]*1., o[1][g]*1.); (ha, fa), (hb, fb) = h(d[a]), h(d[b]); q = np.array([np.bincount(inv, w) for w in (ha, fa, hb, fb, np.ones(g.sum()))])
    f = lambda q: 100*((q[0]-q[1])/(q[4]-q[1])-(q[2]-q[3])/(q[4]-q[3])); s = [f(q[:, rng.integers(0, len(u), len(u))].sum(1)) for _ in range(4000)]; return f(q.sum(1)), np.std(s), np.mean(np.array(s) <= 0)
for name, n in (("V", 30471), ("both", 17527), ("V", 48585), ("both", 26542)):
    for rad in (1., 1.5):
        d2 = O[(3, 4), name, n, rad]; d1 = O[(1, 2), name, n, rad]; al = {k: [np.concatenate(x) for x in zip(d1[k], d2[k])] for k in K}
        print(f"{name} {n} {rad}px", " | ".join(f"{a}-{b}: frames 3-4 %+.2f+-%.2f (P<=0 %.3f), all four %+.2f+-%.2f"%(*boot(d2, a, b, (3, 4)), *boot(al, a, b, (1, 2, 3, 4))[:2]) for a, b in (("A", "avg4"), ("A", "R1"), ("avg4", "R1"), ("avg4", "rival"))), flush=True)
