"""figure.py TAG: eight blends that the network's list misses and Method E finds on the simulated field (true stars known). Writes blends.png."""
import sys, numpy as np, simscore as Z, evidence as V, variants as X; import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
g, s = X.g, X.s; F = g["F"]; x, y, v = (F[k].astype(float) for k in "xyv"); c = np.load(Z.W/f"cat_{sys.argv[1]}.npz"); n = int(48585*g["area"]); b = X.build(c, *X.FINAL); h, th = g["score"](b, "v", n); h0, t0 = g["score"](X.base, "v", n); im = np.load(Z.W/"desk_field.npy")[1]
new = np.flatnonzero(h & ~h0 & s.close & (x > 20) & (x < 1003) & (y > 20) & (y < 1003)); lost = np.flatnonzero(h0 & ~h & s.U); print("stars at 22.5-24 won", (h & ~h0 & s.U).sum(), "lost", len(lost)); ex = np.random.default_rng(2).choice(new, 8, replace=False)     # chosen at random among the won ones
fig, ax = plt.subplots(3, 8, figsize=(20, 8)); r = 10; a = b["added"]; L = b["rank"] >= th
for i, j in enumerate(ex):
    X0, Y0 = int(round(x[j])), int(round(y[j])); w = np.s_[Y0-r:Y0+r+1, X0-r:X0+r+1]; e = (X0-r-.5, X0+r+.5, Y0-r-.5, Y0+r+.5); q = lambda p: (abs(p[:, 0]-X0) < r) & (abs(p[:, 1]-Y0) < r)
    for k, I in enumerate((F["obs"][1][w], np.arcsinh(im[w]/881), np.arcsinh(F["ideal"][1][w]/881))): ax[k, i].imshow(I, origin="lower", extent=e, cmap="gray_r"); ax[k, i].set_xticks([]); ax[k, i].set_yticks([])
    z = q(np.c_[x, y]) & (v < 24.6); ax[0, i].scatter(x[z], y[z], s=np.clip(60*10**(-.2*(v[z]-23)), 4, 200), facecolors="none", edgecolors="c"); p = b["p"]; m = q(p) & L
    for k in (0, 1, 2): ax[k, i].plot(*p[m & ~a].T, "o", color="orange", ms=5); ax[k, i].plot(*p[m & a].T, "x", color="red", ms=11, mew=2.5)
    ax[0, i].set_title(f"V {v[j]:.2f}, {s.nn[j]:.1f} px")
[ax[k, 0].set_ylabel(l) for k, l in enumerate(("observed F555W", "network", "ideal"))]; fig.suptitle("Eight random blended stars won by Method E (simulated M32; title: magnitude, distance of the nearest star). Cyan: true stars brighter than 24.6. Orange: network peaks in the 5 sigma list. Red crosses: stars added from the observed pixels."); plt.tight_layout(); plt.savefig(Z.W.parent/"blends.png", dpi=60)
