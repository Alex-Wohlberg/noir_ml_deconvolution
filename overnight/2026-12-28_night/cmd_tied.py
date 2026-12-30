"""cmd_tied.py   CMD of the clean real frame with colours from the tied PSF fit (tied.py) for the combined method and the rival.
cmd_tied_both.png: the 26,542 best stars by the weaker filter, combined with new colours | combined with old colours | rival with the same fit.   cmd_tied_f555w.png: the 30,471 best stars found in F555W, F435W read there, combined | rival, both fitted.
F555W magnitude is always the image's; only the colour changes. Zero points put on the rival's box values from bright stars both found."""
import sys, pickle; from pathlib import Path; H = Path(__file__).resolve().parent; sys.path[:0] = ["/home/alex/noir_ml/mycode/overnight/hybrid"]
import numpy as np, hybrid as HY; S = HY.S; from scipy.spatial import cKDTree; import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
cat = pickle.load(open(H/"tied_cache/cats.pkl", "rb")); D = {a: cat[a, 0] for a in ("hyb", "rival")}; mad = S.A.mad; r = D["rival"]; C = {}
for a, c in D.items():
    z = np.load(H/f"tied_cache/fit_{a}_0.npz"); g = (z[S.B] > 0) & (z[S.V] > 0); q = np.full(len(c["v"]), np.nan); q[z["k"][g]] = -2.5*np.log10(z[S.B][g]/z[S.V][g]); C[a, "new"] = q; C[a, "old"] = np.where((c["sb"] > 0) & (c["sv"] > 0), c["b"]-c["v"], np.nan); C[a, "fitted"] = np.isin(np.arange(len(q)), z["k"])
ref = r["b"]-r["v"]; V = {}
for a, c in D.items():
    d, j = cKDTree(c["p"]).query(r["p"]); g = (d <= 1) & (r["v"] > 19) & (r["v"] < 21) & (r["sb"] > 10) & (c["sb"][j] > 10); V[a] = c["v"]-np.median(c["v"][j[g]]-r["v"][g])
    for w in ("new", "old"): o = np.nanmedian(C[a, w][j[g]]-ref[g]); C[a, w] = C[a, w]-o; print(a, w, "colour zero point", round(float(o), 3), "from", int(g.sum()), "stars")
def draw(panels, N, how, title, out):
    fig, ax = plt.subplots(1, len(panels), figsize=(4.4*len(panels)+.4, 7.2), sharex=True, sharey=True); print("\n"+out)
    for q, (a, w, lab) in zip(ax, panels):
        c = D[a]; s = np.minimum(c["sv"], c["sb"]) if how == "vb" else c["sv"]; k = s >= np.sort(s)[-N]; x, y = C[a, w][k], V[a][k]; n = np.isfinite(x); out_ = n & ((x < -.9) | (x > 1.6) | (y > 24.6) | (y < 18.3)); m = lambda lo, hi: mad(x[n & (y >= lo) & (y < hi)])
        print(f"  {lab:46s} listed {k.sum()}, in the fit {C[a, 'fitted'][k].sum()}, no F435W light {(~n).sum()}, off the plot {out_.sum()}, spread {mad(x[n]):.3f}; spread at 21-21.5 {m(21, 21.5):.3f}, 22-22.5 {m(22, 22.5):.3f}, 22.5-23 {m(22.5, 23):.3f}, 23-23.5 {m(23, 23.5):.3f}, 23.5-24 {m(23.5, 24):.3f}")
        q.scatter(x, y, s=2.5, c="k", alpha=.25, linewidths=0, rasterized=True); q.set_title(lab, fontsize=10, loc="left", pad=20); q.text(0, 1.012, f"{n.sum():,} stars    colour MAD {mad(x[n]):.3f}", transform=q.transAxes, fontsize=8.5, color="0.3"); q.set_xlabel("F435W $-$ F555W"); q.tick_params(direction="in", top=True, right=True)
    ax[0].set_xlim(-.9, 1.6); ax[0].set_ylim(24.6, 18.3); ax[0].set_ylabel("F555W"); fig.suptitle(title, fontsize=10); fig.text(.5, .008, "All panels on the reference's zero points. The magnitude axis is INSTRUMENTAL (~4.4 mag offset).", ha="center", fontsize=7, color="0.4"); fig.tight_layout(rect=(0, .02, 1, .98)); fig.savefig(H/out, dpi=160); plt.close(fig)
O, R = "REFERENCE (Lucy-Richardson), same PSF fit", "COMBINED METHOD, new colours (PSF fit)"
draw([("hyb", "new", R), ("hyb", "old", "COMBINED METHOD, old colours"), ("rival", "new", O)], 26542, "vb", "M32 / HST ACS-HRC  --  the 26,542 most significant stars of each method (weaker filter decides)", "cmd_tied_both.png")
draw([("hyb", "new", R), ("rival", "new", O)], 30471, "v", "M32 / HST ACS-HRC  --  the 30,471 most significant F555W stars, F435W read at the same place", "cmd_tied_f555w.png")
