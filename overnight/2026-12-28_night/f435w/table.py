"""table.py   task 3: paper benchmark in F435W, and colours, for PSF fitting, Lucy-Richardson and this work. Simulated field with a known star list (home ground of the network)."""
from score import *
import glob, warnings; warnings.filterwarnings("ignore")
T = truth(F); tx, ty, tv = T; PB_ = np.load(PB/"cache/cats.npz"); full = lambda a: (lambda z: ([z.__setitem__(np.s_[i:i+128, j:j+128], t) for (i, j), t in zip(TILES, a)], z)[1])(np.zeros((P, P)))
# known answer first
k = tv < 25; f0 = 10**(-.4*(tv-ZP)); rng = np.random.default_rng(1); a = lambda lo, hi: (tv >= lo) & (tv < hi)
for n, c in (("true list (expect 1, 0)", np.c_[tx, ty, f0][k]), ("60% of it, 0.10 mag errors (0.6, 0.10)", np.c_[tx, ty, f0*10**(-.4*rng.normal(0, .1, len(f0)))][k & (rng.random(len(f0)) < .6)])):
    r = evaluate(c, T, vmax=24.5); print(f"test: {n}: complete {comp(r, a(22, 23)):.3f} scatter {mad((lambda d: d[np.isfinite(d)])(r['dm'][a(22, 23)])):.3f}")
runs = sorted(glob.glob(str(H/"cache/ours_sim_?.npy"))); print(len(runs), "solves averaged"); C = {"PSF fitting": np.load(H/"cache/psffit.npy"), "This work": image_cat(full(np.mean([np.load(r) for r in runs], 0))), "Lucy-Richardson": image_cat(np.load(H/"cache/rival.npy"))}
np.savez(H/"cache/cats.npz", **{k_: v for k_, v in zip(("psffit", "ours", "rival"), C.values())}); CV = {k_: PB_[q] for k_, q in zip(C, ("psffit", "ours", "rival"))}
tid = {(i, j): n for n, (i, j) in enumerate(TILES)}; tile = np.array([tid[int(round(y))//128*128, int(round(x))//128*128] for x, y in zip(tx, ty)]); per = [np.flatnonzero(tile == t) for t in range(32)]; R_ = np.random.default_rng(0); draws = [np.concatenate([per[t] for t in R_.integers(0, 32, 32)]) for _ in range(200)]
S5 = ZP-2.5*np.log10(5*SIG1); r = {m: evaluate(c, T, vmax=24.5) for m, c in C.items()}; print(f"\nF435W, list to 24.5 (5 sigma = {S5:.2f}): completeness +- tiles, scatter, bias")
for lo in np.arange(20, 24, .5):
    q = a(lo, lo+.5); print(f"{lo:.1f} n{q.sum():5d}  "+"  |  ".join(f"{m} {comp(r[m], q):.3f}+-{np.std([comp(r[m], d[q[d]]) for d in draws]):.3f} {mad(r[m]['dm'][q & np.isfinite(r[m]['dm'])]):.3f} {np.nanmedian(r[m]['dm'][q]):+.3f}" for m in C))
n = min(int(inside(c[:, 0], c[:, 1]).sum()) for c in C.values())
for lab, kw in ((f"brighter than {S5:.2f} (5 sigma)", dict(vmax=S5)), ("brighter than 24.5", dict(vmax=24.5)), (f"equal lists, {n} brightest", dict(n=n))):
    print(" ", lab)
    for m, c in C.items(): z = evaluate(c, T, **kw); q = a(22, S5); print(f"    {m:16s} {z['n']:5d} sources: {z['real']:5d} real {z['n']-z['real']:5d} false ({z['real']/z['n']:.1%} real); complete 22-{S5:.1f} {comp(z, q):.3f}+-{np.std([comp(z, d[q[d]]) for d in draws]):.3f}; zero point {z['zp']:+.3f}")
# ---- second matching code: mutual nearest within 1 px, no one-to-one trick
print("\nsecond matching code (mutual nearest, 1 px and 1 mag, cut 24.5, chance not removed) against the first at the same rule-set")
kk = tv < 25; X = np.c_[tx, ty][kk]; Vv = tv[kk]; sec = {}
for m, c in C.items():
    c = c[inside(c[:, 0], c[:, 1]) & (c[:, 2] > 0)]; mg = ZP-2.5*np.log10(c[:, 2])-r[m]["zp"]; g = mg < 24.5; c, mg = c[g], mg[g]; d, j = cKDTree(c[:, :2]).query(X); d2, j2 = cKDTree(X).query(c[:, :2]); h = (d < 1.5) & (abs(mg[j]-Vv) < 1) & (j2[j] == np.arange(len(X))); print(f"  {m:16s} "+"  ".join(f"{lo}-{lo+.5}: {h[(Vv >= lo) & (Vv < lo+.5)].mean():.3f} vs {(r[m]['j'][a(lo, lo+.5)] >= 0).mean():.3f}" for lo in np.arange(21, 24, .5)))
# ---- colour: each filter's own list matched to the truth separately, stars found in BOTH filters by the method
o = np.argsort(F["v"][inside(F["x"], F["y"]) & (F["v"] < 26.5)]); w = inside(F["x"], F["y"]) & (F["v"] < 26.5); w = np.flatnonzero(w)[o]; vx, vy, vv, vb = (F[q][w].astype(float) for q in ("x", "y", "v", "b"))
ZP0 = ZP; import score; E = {}; col = vb-vv
for m in C:
    bt = (vx, vy, vb); oo = np.argsort(vb); eb = evaluate(C[m], (vx[oo], vy[oo], vb[oo]), vmax=24.5); db = np.full(len(vv), np.nan); db[oo] = eb["dm"]; score.ZP = ZPV; ev = evaluate(CV[m], (vx, vy, vv), vmax=24.5); score.ZP = ZP0; E[m] = db-ev["dm"]
    fl = np.zeros(len(vv)); fl[oo] = eb["fl"]; E[m+"b"] = np.isfinite(E[m]) & (abs(E[m]) < .3)
print("\ncolour F435W-F555W, own lists to 24.5 in each filter; found in both (%), of those colour within 0.3 mag, scatter, bias; then scatter on stars found by ALL three")
for lo in np.arange(20, 24, .5):
    q = (vv >= lo) & (vv < lo+.5); al = q & np.all([np.isfinite(E[m]) for m in C], 0); print(f"F555W {lo:.1f} n{q.sum():5d}  "+"  |  ".join(f"{m} {100*np.isfinite(E[m][q]).mean():.0f}% {100*E[m+'b'][q].mean():.0f}% {mad(E[m][q & np.isfinite(E[m])]):.3f} {np.nanmedian(E[m][q]):+.3f}" for m in C)+f"  || same {al.sum()} stars: "+"/".join(f"{mad(E[m][al]):.3f}" for m in C))
for nm, s in (("blue (< 0.3)", col < .3), ("red (>= 0.3)", col >= .3)): q = s & (vv >= 22.5) & (vv < 24); print(f"  {nm} F555W 22.5-24: good colour "+"  ".join(f"{m} {100*E[m+'b'][q].mean():.1f}%" for m in C)); 
q = (vv >= 22.5) & (vv < 23.5); al = q & np.all([np.isfinite(E[m]) for m in C], 0); print("  pull toward the average colour (slope of error on true colour, 22.5-23.5, same stars): "+"  ".join(f"{m} {np.polyfit(col[al], np.clip(E[m][al], -1, 1), 1)[0]:+.3f}" for m in C))
