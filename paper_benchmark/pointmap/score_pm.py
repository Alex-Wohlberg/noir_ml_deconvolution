"""score_pm.py    lists of equal length from the plain images and from the probability maps, simulated field, true stars known"""
import sys; from pathlib import Path; D = Path(__file__).resolve().parent; sys.path.insert(0, str(D.parent))
from score import *
import glob
T = truth(F); tx, ty, tv = T; TR = cKDTree(np.c_[tx, ty]); tile = np.round(ty).astype(int)//128*8+np.round(tx).astype(int)//128; U = np.unique(tile)
b = tv < 24.5; nn = cKDTree(np.c_[tx, ty][b]).query(np.c_[tx, ty], k=2)[0][:, 1]; close = b & (tv >= 21) & (tv < 23.8) & (nn > 1.5) & (nn < 3); apart = b & (tv >= 21) & (tv < 23.8) & (nn > 5)
def pmcat(w):
    fs = sorted(glob.glob(str(D/f"pm_{w}_*_f0.npy"))); q = np.mean([np.load(f)+np.load(f.replace("_f0", "_f1")) for f in fs], 0); out = []
    for k, (i, j) in enumerate(TILES):
        p = q[k, 0]; s = 9*uniform_filter(p, 3); g = gaussian_filter(p, .5); y, x = np.nonzero((g >= maximum_filter(g, 3)) & (s > .02)); W = [(d, e) for d in (-1, 0, 1) for e in (-1, 0, 1)]; ok = (y > 0) & (y < 127) & (x > 0) & (x < 127); y, x = y[ok], x[ok]
        z = lambda c: sum(p[y+d, x+e]*(q[k, c][y+d, x+e]+(e if c == 2 else d if c == 3 else 0)) for d, e in W)/s[y, x]                  # position and magnitude averaged over the 3x3 block, weighted by p
        out.append(np.c_[x+j+z(2), y+i+z(3), 10**(-.4*(z(1)-ZP)), s[y, x]])
    return np.concatenate(out), len(fs)
def top(c, rank, n): c = c[inside(c[:, 0], c[:, 1])]; r = rank(c); return c[np.argsort(-r)[:n]]
ours = np.zeros((P, P)); a4 = np.mean([np.load(H/f"cache/ours_sim_{k}.npy").reshape(-1, 128, 128) for k in (1, 2, 3, 4)], 0); one = ours.copy()
for q, (i, j) in enumerate(TILES): ours[i:i+128, j:j+128] = a4[q]; one[i:i+128, j:j+128] = np.load(H/"cache/ours_sim_1.npy").reshape(-1, 128, 128)[q]
fl = lambda c: c[:, 2]; pr = lambda c: c[:, 3]
C = {"one solve, plain": (image_cat(one), fl), "average, plain (as now)": (image_cat(ours), fl), "Lucy-Richardson, plain": (image_cat(np.load(H/"cache/rival.npy").astype(float)), fl)}
for w, n in (("one", "one solve -> map"), ("avg", "average -> map"), ("runs4", "four solves -> map"), ("rival", "Lucy-Richardson -> map"), ("obs", "observed image only -> map")):
    try: c, k = pmcat(w); C[f"{n} (x{k})"] = (c, pr)
    except Exception as e: print("missing", w, e)
rng = np.random.default_rng(0); draws = rng.integers(0, len(U), (400, len(U)))
for N, name in ((4363, "5 sigma length"), (7000, "3 sigma length")):
    print(f"\n{N} sources ({name}); stars in truth: 22-23.8 {int(((tv>=22)&(tv<23.8)).sum())}, 22.5-24 {int(((tv>=22.5)&(tv<24)).sum())}, close pairs (1.5-3 px) {int(close.sum())}\n{'':34s} real false | found 22.5-23 23-23.5 23.5-24 | 22.5-24 | close  apart | px error | mag scatter 22-23 / 23-24, bias 23-24"); keep = {}
    for n, (c, rk) in C.items():
        r = evaluate(top(c, rk, N), T, vmax=99); m = r["j"] >= 0; d = np.hypot(r["c"][r["j"], 0]-tx, r["c"][r["j"], 1]-ty); a = lambda lo, hi: (tv >= lo) & (tv < hi); keep[n] = r
        print(f"{n:34s} {r['real']:4d} {r['n']-r['real']:4d} |     {comp(r, a(22.5, 23)):.3f}   {comp(r, a(23, 23.5)):.3f}   {comp(r, a(23.5, 24)):.3f} | {comp(r, a(22.5, 24)):.3f}   | {comp(r, close):.3f}  {comp(r, apart):.3f} |  {np.median(d[m & a(22.5, 24)]):.2f}    | {mad(r['dm'][m & a(22, 23)]):.3f} / {mad(r['dm'][m & a(23, 24)]):.3f}  {np.median(r['dm'][m & a(23, 24)]):+.3f}")
    s = (tv >= 22.5) & (tv < 24)
    for x, y in (("average -> map", "average, plain"), ("four solves -> map", "average, plain"), ("four solves -> map", "average -> map"), ("average -> map", "Lucy-Richardson -> map"), ("average, plain", "Lucy-Richardson, plain")):
        try: rx, ry = [next(v for k, v in keep.items() if k.startswith(z)) for z in (x, y)]
        except StopIteration: continue
        dif = ((rx["j"] >= 0)*1.-rx["fl"])-((ry["j"] >= 0)*1.-ry["fl"]); S = np.array([[dif[s & (tile == u)].sum(), (s & (tile == u)).sum()] for u in U]); B = S[draws].sum(1); print(f"   {x} minus {y}: {100*dif[s].mean():+.1f} +- {100*(B[:, 0]/B[:, 1]).std():.1f} points at 22.5-24")
