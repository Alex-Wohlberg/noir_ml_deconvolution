"""pooled.py: both development groups together (8 fields per size, neither used for choosing the setting)."""
from dev import *
A = {"LR": None, "G": ("G+E", dict(none=True)), "G+E": ("G+E", SET), "blind": ("blind+E(right)", dict(none=True)), "blind+E(right)": ("blind+E(right)", SET), "G+E x0.97": ("G+E x0.97", SET)}; print("setting", SET, "| 8 fields per size, groups ge_dev and ge_dev2")
for c in DEV:
    for s in (5, 7):
        X = {a: [] for a in A}
        for g in ("ge_dev", "ge_dev2"): use(g); T = VS.truth(c); N = VS.lengths(c, T)[2][s]; [X[a].append(measure(T, [VS.listed(t["rl"]) for t in T] if k is None else lists(g, c, k[0], **k[1]), N)) for a, k in A.items()]
        Y = {k: {**{z: sum(r[z] for r in v) for z in ("n", "false", "empty", "added", "addfalse")}, "bins": {b: np.concatenate([r["bins"][b] for r in v], 1) for b in v[0]["bins"]}, "bias": np.mean([r["bias"] for r in v]), "q": np.concatenate([r["q"] for r in v], 1)} for k, v in X.items()}; print(f"\n{c}, S/N {s} list"); [print(line(k, r)) for k, r in Y.items()]
        for a, b in (("G+E", "G"), ("G+E", "LR"), ("G+E", "blind"), ("G+E", "blind+E(right)"), ("G", "blind"), ("G+E", "G+E x0.97")): print(f"    {a} - {b}: {sh(dif(Y[a]['q'], Y[b]['q']))}   S/N 1.5-4 {sh(dif(Y[a]['bins'][1.5, 4], Y[b]['bins'][1.5, 4]))}   all above 1.5 {sh(dif(Y[a]['bins'][1.5, 1e9], Y[b]['bins'][1.5, 1e9]))}")
