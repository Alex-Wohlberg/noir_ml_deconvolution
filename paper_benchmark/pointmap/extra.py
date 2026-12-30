"""extra.py    is the probability honest, whose brightness is better, how blurred is the average, and the picture"""
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(open("/home/alex/noir_ml/mycode/paper_benchmark/pointmap/score_pm.py").read())
from benchmark_eval import sky_stats
c, _ = pmcat("avg"); c = c[inside(c[:, 0], c[:, 1])]; near = TR.query(c[:, :2])[0]; bt = cKDTree(np.c_[tx, ty][b]); dn = bt.query(c[:, :2])[0]; ch = np.mean([bt.query(c[:, :2]+np.array(s))[0] < 1 for s in ((7, 5), (-6, 8), (9, -7))])
print("stated probability -> share with a true star (brighter than 24.5) within 1 px")
for lo, hi in ((.02, .1), (.1, .3), (.3, .5), (.5, .7), (.7, .9), (.9, 1.5)): k = (c[:, 3] >= lo) & (c[:, 3] < hi); print(f"  {lo}-{hi}: n {k.sum():5d} mean p {np.minimum(c[k, 3], 1).mean():.2f}  true {np.mean(dn[k] < 1):.2f}")
sub = np.zeros((P, P))
for i, j in TILES: t = ours[i:i+128, j:j+128]; sub[i:i+128, j:j+128] = t-sky_stats(t)[0]
box = 9*uniform_filter(sub, 3); iy, ix = np.rint(c[:, 1]).astype(int), np.rint(c[:, 0]).astype(int); h = c.copy(); h[:, 2] = np.maximum(box[iy, ix], 1e-3); h = h[h[:, 2] > 1]
print("chosen by the map, brightness from map / from the average image")
for N in (4363, 7000):
    for n, q, rk in (("map brightness", c, pr), ("average-image brightness", h, pr), ("average-image brightness, ranked by it", h, fl), ("plain average", C["average, plain (as now)"][0], fl)):
        r = evaluate(top(q, rk, N), T, vmax=99); m = r["j"] >= 0; a = lambda lo, hi: (tv >= lo) & (tv < hi); print(f"  {N} {n:40s} real {r['real']} false {r['n']-r['real']}  found 22.5-24 {comp(r, a(22.5, 24)):.3f} close {comp(r, close):.3f} | scatter "+" ".join(f"{mad(r['dm'][m & a(*z)]):.3f}" for z in ((21, 22), (22, 23), (23, 24)))+" | slope of error with true magnitude, 22.5-24: "+f"{np.polyfit(tv[m & a(22.5, 24)], r['dm'][m & a(22.5, 24)], 1)[0]:+.2f}")
idl = F["ideal"][1].astype(float)
for lo, hi in ((20, 22), (22, 23), (23, 24)):
    iso = (tv > lo) & (tv < hi) & (nn > 5); y, x = np.rint(ty[iso]).astype(int), np.rint(tx[iso]).astype(int); s = []
    for n, im in (("one solve", one), ("average", ours), ("Lucy-Richardson", np.load(H/"cache/rival.npy").astype(float)), ("truth image", idl)): st = np.mean([im[a-3:a+4, d-3:d+4] for a, d in zip(y, x)], 0); st = st-np.median(np.r_[st[0], st[-1], st[:, 0], st[:, -1]]); s.append(f"{n} {st[3, 3]/st[1:6, 1:6].sum():.2f}")
    print(f"stacked isolated stars {lo}-{hi} (n {iso.sum()}), share of the 5x5 light in the star's own pixel: "+", ".join(s))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
pim, tim, mp = np.zeros((P, P)), np.zeros((P, P)), np.zeros((P, P)); k = h[:, 3] > .5; np.add.at(pim, (np.rint(h[k, 1]).astype(int), np.rint(h[k, 0]).astype(int)), h[k, 2]); g = tv < 24.5; np.add.at(tim, (np.rint(ty[g]).astype(int), np.rint(tx[g]).astype(int)), 10**(-.4*(tv[g]-ZP)))
q = np.mean([np.load(f)+np.load(f.replace("_f0", "_f1")) for f in glob.glob(str(D/"pm_avg_*_f0.npy"))], 0)
for u, (i, j) in enumerate(TILES): mp[i:i+128, j:j+128] = q[u, 0]
fig, ax = plt.subplots(3, 5, figsize=(15, 9.4)); S = lambda im: np.arcsinh(im/881.)
for r, t in enumerate((3, 14, 25)):
    i, j = TILES[t]; w = np.s_[i+36:i+84, j+36:j+84]
    for a, (n, im, cm, hi) in zip(ax[r], (("Observed", F["obs"][1], "gray", None), ("Average of 4 solves", S(sub), "gray", 5), ("Star probability", mp, "magma", 1), ("Point image: P > 0.5, light from the average", S(pim), "gray", 5), ("True stars brighter than 24.5", S(tim), "gray", 5))):
        a.imshow(im[w], cmap=cm, origin="lower", vmin=None if hi is None else 0, vmax=hi if hi else np.percentile(im[w], 99.5), interpolation="nearest"); a.set_xticks([]); a.set_yticks([])
        if r == 0: a.set_title(n, fontsize=10)
fig.suptitle("Simulated m32 field, F555W, 48 x 48 px patches the map was not trained on", fontsize=12); fig.tight_layout(); fig.savefig(D/"point_image.png", dpi=110)
