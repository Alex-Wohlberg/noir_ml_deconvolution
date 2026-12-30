"""cmd.py   CMD of the clean real frame. Combined method (found and ranked by the small networks, measured on the solver mean) | solver mean alone | rival's method (rl_rival).
Equal number of stars in every panel, each ranked by its own weaker filter. Zero points put on the rival's from bright stars both found."""
import numpy as np, hybrid as H, test as X; S = H.S; from scipy.spatial import cKDTree
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
mad = S.A.mad; _, c = X.one(0); D = {n: c[n] for n in ("hyb", "all4", "rival")}; r = D["rival"]; LAB = dict(hyb="COMBINED (one-pass finds, diffusion measures)", all4="DIFFUSION SOLVER ALONE", rival="REFERENCE METHOD (Lucy-Richardson)")
Z = {"rival": (0, 0)}
for n in ("hyb", "all4"): d, j = cKDTree(D[n]["p"]).query(r["p"]); g = (d <= 1) & (r["v"] > 19) & (r["v"] < 21) & (r["sb"] > 10) & (D[n]["sb"][j] > 10); Z[n] = tuple(float(np.median(D[n][k][j[g]]-r[k][g])) for k in "vb"); print(n, "zero points v,b", np.round(Z[n], 3))
for N in (12233, 26542):
    L = {}
    for n, q in D.items(): s = np.minimum(q["sv"], q["sb"]); k = s >= np.sort(s)[-N]; v, b = q["v"]-Z[n][0], q["b"]-Z[n][1]; L[n] = (b[k]-v[k], v[k], q["p"][k])
    print(f"\n{N} stars each"); fig, ax = plt.subplots(1, 3, figsize=(13.2, 7.2), sharex=True, sharey=True)
    for a, (n, (col, v, p)) in zip(ax, L.items()):
        o = [cKDTree(L[m][2]).query(p)[0] <= 1.5 for m in L]; print(f"  {n:5s} spread {mad(col):.3f}, not in the other lists (1.5 px): "+" ".join(f"{m} {(~x).sum()}" for m, x in zip(L, o) if m != n)+f"; pairs closer than 2 px {len(cKDTree(p).query_pairs(2))}; no solver light {int((v > 28).sum())}; per half mag from 18.5 {np.histogram(v, np.arange(18.5, 25.1, .5))[0].tolist()}")
        a.scatter(col, v, s=4 if N < 2e4 else 2.5, c="k", alpha=.35 if N < 2e4 else .25, linewidths=0, rasterized=True); a.set_title(LAB[n], fontsize=10, loc="left", pad=20); a.text(0, 1.012, f"{len(v):,} stars    colour MAD {mad(col):.3f}", transform=a.transAxes, fontsize=8.5, color="0.3"); a.set_xlabel("F435W $-$ F555W"); a.tick_params(direction="in", top=True, right=True)
    ax[0].set_xlim(-.9, 1.6); ax[0].set_ylim(24.4, 18.3); ax[0].set_ylabel("F555W"); fig.suptitle(f"M32 / HST ACS-HRC  --  colour-magnitude diagram, the {N:,} most significant stars of each method (weaker filter decides)", fontsize=10)
    fig.text(.5, .008, "All panels on the reference's zero points. The magnitude axis is INSTRUMENTAL (~4.4 mag offset).", ha="center", fontsize=7, color="0.4"); fig.tight_layout(rect=(0, .02, 1, .98)); fig.savefig(H.SM.parent/f"cmd_{N}.png", dpi=160); plt.close(fig)
