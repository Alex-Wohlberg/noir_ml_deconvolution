"""score_all.py sim | real     our average with the all-star map against plain Lucy-Richardson (no map on the rival), ALL magnitudes"""
import sys, glob; from pathlib import Path; D = Path(__file__).resolve().parent; sys.path.insert(0, str(D.parent))
from scipy.ndimage import gaussian_filter, maximum_filter, uniform_filter
import numpy as np
RANKS = ("sum", "peak", "bright"); USE = open(D/"all/rank.txt").read().strip() if (D/"all/rank.txt").exists() else "sum"
def stars(q, corners, img, half=128):
    """q (tiles, 4, 128, 128), img full frame with own sky removed -> x, y, light of the average image (3x3), and the three ranks"""
    B = 9*uniform_filter(img, 3); out = []; W = [(d, e) for d in (-1, 0, 1) for e in (-1, 0, 1)]
    for t, (i, j) in zip(q.astype(float), corners):
        p = t[0]; g = gaussian_filter(p, .5); y, x = np.nonzero((g >= maximum_filter(g, 3)) & (g > .005)); ok = (y > 0) & (y < 127) & (x > 0) & (x < 127); y, x = y[ok], x[ok]; s = sum(p[y+d, x+e] for d, e in W)
        z = lambda c: sum(p[y+d, x+e]*(t[c][y+d, x+e]+(e if c == 2 else d)) for d, e in W)/s; X, Y = x+j+z(2), y+i+z(3); iy, ix = np.rint(Y).astype(int).clip(0, img.shape[0]-1), np.rint(X).astype(int).clip(0, img.shape[1]-1); f = B[iy, ix]
        out.append(np.c_[X, Y, f, s, g[y, x], f])
    c = np.concatenate(out); return c[c[:, 2] > 0]
def main_sim():
    from score import evaluate, comp, image_cat, inside, TILES, F, H, P, truth, cKDTree, mad
    from benchmark_eval import sky_stats
    k = inside(F["x"], F["y"]); o = np.argsort(F["v"][k]); T = tuple(F[a][k][o] for a in "xyv"); tv = T[2]          # every star, down to 28
    a4 = np.mean([np.load(H/f"cache/ours_sim_{k}.npy").reshape(-1, 128, 128) for k in (1, 2, 3, 4)], 0); ours = np.zeros((P, P)); raw = ours.copy()
    for t, (i, j) in zip(a4, TILES): raw[i:i+128, j:j+128] = t; ours[i:i+128, j:j+128] = t-sky_stats(t)[0]
    C = {"rival, plain": (image_cat(np.load(H/"cache/rival.npy").astype(float)), 2), "ours, plain average": (image_cat(raw), 2)}
    for lim in ("28", "24.5"):
        fs = sorted(glob.glob(str(D/f"all/sim_{lim}_*_f0.npy"))); q = np.zeros((32, 4, 128, 128))
        for f in fs: q[0::2] += np.load(f)/len(fs); q[1::2] += np.load(f.replace("_f0", "_f1"))/len(fs)
        c = stars(q, TILES, ours)
        for n, r in enumerate(RANKS): C[f"ours + map {lim}, rank {r}"] = (c, 3+n)
    bins = [(21, 22), (22, 23), (23, 24), (24, 25), (25, 26), (26, 28)]; print("stars per bin", [int(((tv >= a) & (tv < b)).sum()) for a, b in bins], "all", len(tv)); tile = np.round(T[1]).astype(int)//128*8+np.round(T[0]).astype(int)//128; U = np.unique(tile); dr = np.random.default_rng(0).integers(0, len(U), (400, len(U)))
    for N in (4363, 7000, 10000):
        print(f"\n{N} sources{'':24s} real false | found "+"  ".join(f"{a}-{b}" for a, b in bins)+" | 21-25 all | minus rival 21-25 | mag scatter 22-23 23-24 24-25"); keep = {}
        for n, (c, rk) in C.items():
            c = c[inside(c[:, 0], c[:, 1])]; c = c[np.argsort(-c[:, rk])[:N]]; r = evaluate(c, T, vmax=99); keep[n] = r; s = (tv >= 21) & (tv < 25); e = (lambda q: (q["j"] >= 0)*1.-q["fl"]); d = e(r)-e(keep["rival, plain"]); S = np.array([[d[s & (tile == u)].sum(), (s & (tile == u)).sum()] for u in U]); b = S[dr].sum(1)
            print(f"{n:36s} {r['real']:5d} {r['n']-r['real']:5d} |       "+" ".join(f"{comp(r, (tv >= a) & (tv < b_)):.3f}" for a, b_ in bins)+f" | {comp(r, s):.3f} | {100*d[s].mean():+.1f} +- {100*(b[:, 0]/b[:, 1]).std():.1f} | "+" ".join(f"{mad(r['dm'][(r['j'] >= 0) & (tv >= a) & (tv < a+1)]):.3f}" for a in (22, 23, 24)))
def main_real():
    sys.path.insert(0, "/home/alex/noir_ml/mycode/overnight/retrain"); import score_retrain as R; S = (1, 2, 3, 4)
    arms = dict(avg4=("cmd_xb_cross", ("", "_s10", "_s11", "_s12")), rival="rival"); T = {s: dict(np.load(R.D/f"m32_ast/ast{s}_stars.npz")) for s in S}; cat = {(a, s): R.catalogue(arms[a], s) for a in arms for s in (0, *S)}; zp = {a: R.zeros(cat, a, S, T) for a in arms}
    img = {s: R.mosaic(arms["avg4"], s, R.V) for s in (0, *S)}; ib = {s: 9*uniform_filter(R.mosaic(arms["avg4"], s, R.B), 3) for s in (0, *S)}; P_ = R.MT[R.V]["photometry"]; PB = R.MT[R.B]["photometry"]
    for lim in ("28", "24.5"):
        q = np.mean([np.load(f) for f in sorted(glob.glob(str(D/f"all/real_{lim}_*.npy")))], 0)
        for s in (0, *S):
            c = stars(q[s], R.CO, img[s]); i = np.rint(c[:, :2]).astype(int).clip(0, R.W-1); c = c[R.EDGE[i[:, 1], i[:, 0]]]; i = np.rint(c[:, :2]).astype(int); mg = lambda f, p: -2.5*np.log10(np.clip(f, 1e-9, None)/p["exptime"])+p["stmag_zp"]; fb = ib[s][i[:, 1], i[:, 0]]
            for n, r in enumerate(RANKS): cat[f"map {lim} {r}", s] = dict(p=c[:, :2], v=mg(c[:, 2], P_), b=mg(fb, PB), sv=c[:, 3+n], sb=fb)
        for r in RANKS: zp[f"map {lim} {r}"] = zp["avg4"]
    al = lambda k: np.concatenate([T[s][k] for s in S]); v, x, y = al("v"), al("x"), al("y"); cell = (y//256).astype(int)*8+(x//256).astype(int); fr = np.concatenate([np.full(len(T[s]["v"]), s) for s in S]); main = f"map 28 {USE}"; names = ["rival", "avg4", main]+[f"map {l} {r}" for l in ("28", "24.5") for r in RANKS if f"map {l} {r}" != main]
    bins = [(21, 22), (22, 22.5), (22.5, 23), (23, 23.5), (23.5, 24), (24, 24.5), (24.5, 25)]; print(f"main comparison fixed before looking: '{main}' against the plain rival, all {len(v)} planted stars 21-25; per bin", [int(((v >= a) & (v < b)).sum()) for a, b in bins]); ALL = v > 0; keep = {}
    for n, N in (("7 sigma list", 30471), ("5 sigma list", 48585), ("longer list", 65000)):
        o = {a: R.score(cat, a, S, T, zp[a], "v", N) for a in names}; keep[n] = o; print(f"\n{n}, {N} sources on the clean frame\n{'':18s} all 21-25 | "+"  ".join(f"{a}-{b}" for a, b in bins)+" | extra")
        for a in names: print(f"{a:18s} {R.comp(o[a], ALL):6.1f}    | "+"  ".join(f"{R.comp(o[a], (v >= p) & (v < q)):6.1f}" for p, q in bins)+f"   | {o[a][4].mean():+.3f}"+(f"   (list only {len(cat[a, 0]['sv'])} long)" if len(cat[a, 0]["sv"]) < N else ""))
        df = lambda a, b, m: "%+.1f +- %.1f" % R.jack(lambda q: R.comp(o[a], m & q)-R.comp(o[b], m & q), cell)
        for a, b in ((main, "rival"), ("avg4", "rival"), (main, "avg4"), (main, "map 24.5 "+USE)): print(f"  {a} minus {b}: all {df(a, b, ALL)} | "+"  ".join(f"{p}-{q}: {df(a, b, (v >= p) & (v < q))}" for p, q in bins))
        print("  main minus rival by planted frame: "+"  ".join(f"{s} {R.comp(o[main], fr == s)-R.comp(o['rival'], fr == s):+.1f}" for s in S))
        ok = np.all([np.isfinite(o[a][2]) for a in ("rival", "avg4", main)], 0); print("  brightness error (median, scatter), stars found by all three: "+"  ".join(f"{p}-{q}: "+" / ".join(f"{a.split()[0]} {np.median(o[a][2][ok & (v >= p) & (v < q)]):+.3f} {R.A.mad(o[a][2][ok & (v >= p) & (v < q)]):.3f}" for a in ("rival", "avg4", main)) for p, q in ((21, 22), (22, 23), (23, 24), (24, 25))))
if __name__ == "__main__": main_sim() if sys.argv[1] == "sim" else main_real()
