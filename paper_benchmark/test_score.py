from score import *
T = truth(F); tx, ty, tv = T; rng = np.random.default_rng(1); a = lambda lo, hi: (tv >= lo) & (tv < hi); f = 10**(-.4*(tv-ZP)); B = ((20, 21), (22, 23), (23, 24))
def show(n, c, vmax=24.5):
    r = evaluate(c, T, vmax=vmax); print(f"{n:52s} n {r['n']:5d} real {r['real']:5d} zp {r['zp']:+.3f} complete "+" ".join(f"{comp(r, a(*b)):.3f}" for b in B)+" scatter "+" ".join(f"{mad((lambda d: d[np.isfinite(d)])(r['dm'][a(*b)])):.3f}" for b in B))
k = tv < 25; show("the true list itself (expect 1, 0)", np.c_[tx, ty, f][k])
show("0.10 mag errors, 0.3 mag offset (0.10, zp +0.3)", np.c_[tx, ty, f*10**(-.4*(rng.normal(0, .1, len(f))+.3))][k])
h = k & (rng.random(len(f)) < .6); show("60% of the stars (expect 0.6)", np.c_[tx, ty, f][h])
z = np.c_[rng.uniform(0, P, 60000), rng.uniform(0, P, 60000), rng.choice(f[k], 60000)]; show("random positions (expect 0)", np.r_[z, np.c_[tx, ty, f][k & (tv < 22)]])
show("ideal image through our image detection (ceiling)", image_cat(F["ideal"][1].astype(float)))
