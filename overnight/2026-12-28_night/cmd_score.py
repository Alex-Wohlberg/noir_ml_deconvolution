"""cmd_score.py   task 5: CMD built as M32's published one: stars FOUND in F555W only, F435W read at those places. A star counts if found in F555W and its colour is within 0.3 mag of the truth.
Frames 101-108 (used before; UNPLANNED look). Colour in two windows, the same for all methods: 3x3 box, and a Gaussian of sigma 1.2 px (fair to the rival's wider stars)."""
import sys; sys.path.insert(0, "/home/alex/noir_ml/mycode/overnight/hybrid")
import numpy as np, hybrid as H, test as X; from scipy.ndimage import gaussian_filter; S = H.S; F = tuple(range(101, 109))
def one(s):
    c = X.one(s)[1]; o = {}
    for n, sol in (("hyb", X.ALL4), ("all4", X.ALL4), ("rival", "rival")):
        q = c[n]; i = np.rint(q["p"]).astype(int).clip(0, S.W-1); g = {b: gaussian_filter(H.mosaic(sol, s, b), 1.2)[i[:, 1], i[:, 0]] for b in (S.V, S.B)}; o[n] = dict(q, gc=np.where((g[S.B] > 0) & (g[S.V] > 0), H.mag(g[S.B], S.B)-H.mag(g[S.V], S.V), np.nan))
    return s, o
if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(3) as ex: cat = {(a, s): c for s, d in ex.map(one, (0, *F)) for a, c in d.items()}
    T = H.load(F); arms = ("hyb", "all4", "rival"); zp = {a: S.zeros(cat, a, F, T) for a in arms}; al = lambda k: np.concatenate([T[s][k] for s in F]); v, col = al("v"), al("b")-al("v"); cell = (al("y")//256).astype(int)*8+(al("x")//256).astype(int); P = (v >= 22.5) & (v < 24)
    def cols(c): return {"box": np.where(c["sb"] > 0, c["b"]-c["v"], np.nan), "gauss": c["gc"]}
    zc = {}
    for a in arms:
        for w in ("box", "gauss"):
            e = []
            for s in F: c, t = cat[a, s], T[s]; m = (t["v"] > 20) & (t["v"] < 22); q = np.flatnonzero(c["sv"] > 10); d, j = S.cKDTree(c["p"][q]).query(np.c_[t["x"], t["y"]][m]); e.append((cols(c)[w][q[j]]-(t["b"]-t["v"])[m])[d <= 1])
            zc[a, w] = np.nanmedian(np.concatenate(e))
    print("colour zero points", {k: round(float(x), 3) for k, x in zc.items()})
    for nm in ("F555W, 7 sigma", "F555W, 5 sigma"):
        N = S.LISTS[nm][1]; o = {}; E = {}
        for a in arms:
            r0 = cat[a, 0]["sv"]; th = np.sort(r0)[-N]
            for w in ("box", "gauss"):
                h, f, dc = [], [], []
                for s in F:
                    t = T[s]
                    for q, out in ((s, h), (0, f)):
                        c = cat[a, q]; j = S.find(c, c["sv"] >= th, t, zp[a]["v"]); d = np.where(j >= 0, cols(c)[w][j]-zc[a, w]-(t["b"]-t["v"]), np.nan); out.append(abs(d) < .3)
                        if q: dc.append(d)
                o[a, w] = [np.concatenate(h).astype(float), np.concatenate(f).astype(float)]; E[a, w] = np.concatenate(dc)
        for w in ("box", "gauss"):
            D = lambda a, b, m: "%+.1f+-%.1f" % S.jack(lambda q: S.comp(o[a, w], m & q)-S.comp(o[b, w], m & q), cell); print(f"\n{nm}, colour from {w}: found with a good colour, 22.5-24: "+"  ".join(f"{a} {S.comp(o[a, w], P):.1f}" for a in arms))
            for a, b in (("hyb", "rival"), ("hyb", "all4"), ("all4", "rival")): print(f"  {a}-{b} {D(a, b, P)} | blue {D(a, b, P & (col < .3))} red {D(a, b, P & (col >= .3))} | "+" ".join(f"{l}: {D(a, b, (v >= l) & (v < l+.5))}" for l in (22, 22.5, 23, 23.5)))
            ok = np.all([np.isfinite(E[a, w]) for a in arms], 0); print("  same stars, colour scatter: "+"  ".join(f"{l}: "+"/".join(f"{S.A.mad(E[a, w][ok & (v >= l) & (v < l+.5)]):.3f}" for a in arms) for l in (21.5, 22, 22.5, 23, 23.5)))
