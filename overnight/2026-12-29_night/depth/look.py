exec(open("why.py").read().split("for w, S_ in sorted")[0])
s_ = np.array(why["no peak within 1.5 px"]); g = np.flatnonzero(U & (eff >= 8)); hits = j[g][hit[j[g]]]
def env(a): 
    n = [k for k in lim2.query_ball_point(T[a], 7) if k != a]; dm = v[n]-v[a] if n else np.array([9.]); r = np.hypot(*(T[n]-T[a]).T) if n else np.array([9.]); return dm.min(), r[dm.argmin()], (10**(-.4*dm)/np.maximum(r, 1)**0).sum(), len(n)
lim2 = cKDTree(T)
for nm, A_ in (("missed", s_), ("found", hits[::8])): E = np.array([env(a) for a in A_]); print(nm, len(A_), "brightest star within 7 px, mag relative to it:", np.percentile(E[:, 0], (10, 25, 50, 75, 90)).round(1), " its distance", np.percentile(E[:, 1], (10, 50, 90)).round(1), " light of all others within 7 px / own light", np.percentile(E[:, 2], (10, 50, 90)).round(1), "stars (all mags)", np.median(E[:, 3]))
im = (net("new_1")+net("base_2"))[1]/2; import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
r = np.random.default_rng(1); ex = r.choice(s_, 8, replace=False); f_, ax = plt.subplots(3, 8, figsize=(20, 8)); h = 10
for i, a in enumerate(ex):
    X, Y = int(round(x[a])), int(round(y[a])); w = np.s_[Y-h:Y+h+1, X-h:X+h+1]; e_ = (X-h-.5, X+h+.5, Y-h-.5, Y+h+.5)
    for k, I_ in enumerate((F["obs"][1][w], np.arcsinh(im[w]/SD[1]), np.arcsinh(F["ideal"][1][w]/SD[1]))): ax[k, i].imshow(I_, origin="lower", extent=e_, cmap="gray_r"); ax[k, i].plot(x[a], y[a], "r+", ms=14); ax[k, i].set_xticks([]); ax[k, i].set_yticks([])
    z = np.flatnonzero((abs(x-X) < h) & (abs(y-Y) < h) & (v < 24.6) & (np.arange(len(x)) != a)); ax[0, i].scatter(x[z], y[z], s=np.clip(60*10**(-.2*(v[z]-23)), 4, 200), facecolors="none", edgecolors="c"); p_ = c["p"]; k = (abs(p_[:, 0]-X) < h) & (abs(p_[:, 1]-Y) < h) & (sn > 1); ax[1, i].scatter(p_[k, 0], p_[k, 1], s=20, c="orange"); ax[0, i].set_title(f"V {v[a]:.2f}, evidence {eff[np.flatnonzero(j == a)[0]]:.0f}")
[ax[k, 0].set_ylabel(l) for k, l in enumerate(("observed", "network", "ideal"))]; plt.tight_layout(); plt.savefig("missed.png", dpi=60)
