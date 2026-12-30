"""cmd_updated.py   the two-panel CMD of cmd_forced.py / plot_cmd, with the current model (average of four `cross` runs) beside the rival's own images (l160 / l640).
Same detection, 3x3 light and dchi2 cut (both filters) as the old figure. Added: our two zero points are put on the rival's from bright stars both found, BEFORE the
cut, because the cut is a magnitude cut. cat.npz keeps every detection."""
import sys, json; from pathlib import Path; from types import SimpleNamespace as NS; H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parents[1]))
import numpy as np, cmd_forced as C; from cmd_two_band import cmd_mode; from scipy.spatial import cKDTree
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = Path("/home/alex/noir_ml/results/cmd_fullframe"); mad = lambda a: 1.4826*np.median(abs(a-np.median(a)))
if not (H/"cat.npz").exists():
    for b in C.BANDS: (H/"avg4"/b).mkdir(parents=True, exist_ok=True); np.save(H/"avg4"/b/"val_recon.npy", np.mean([np.load(R/f"cmd_xb_cross{r}/{b}/val_recon.npy").astype(float) for r in ("", "_s10", "_s11", "_s12")], 0))
    B, cat, _ = C.build(NS(run_dir=H/"avg4", data_prefix="m32_fullj_sc", with_observed=False, nsigma=4., edge=4)); np.savez(H/"cat.npz", **cat)
cat = dict(np.load(H/"cat.npz")); P = {b: json.loads((C.ML/f"data/m32_fullj_sc_{b}/meta.json").read_text())["photometry"] for b in C.BANDS}
def mag(c, k, b): return -2.5*np.log10(np.where(c[k] > 0, c[k], np.nan)/P[b]["exptime"])+P[b]["stmag_zp"]
D = {n: dict(p=np.c_[c["x"], c["y"]], b=mag(c, "cb", "f435w"), v=mag(c, "cv", "f555w"), db=c["db"].copy(), dv=c["dv"].copy()) for n, c in cat.items()}
o, r = D["ours"], D["rival"]; d, j = cKDTree(o["p"]).query(r["p"]); g = (d <= 1) & (r["v"] > 19) & (r["v"] < 21) & np.isfinite(r["b"]) & np.isfinite(o["b"][j]) & np.isfinite(o["v"][j]); z = {k: float(np.median(o[k][j[g]]-r[k][g])) for k in "bv"}; print("our zero point minus the rival's, from", g.sum(), "stars at 19-21:", {k: round(x, 3) for k, x in z.items()}, "colour", round(z["b"]-z["v"], 3))
for cut in (470, 100):
    raw = {n: int(((c["db"] >= cut) & (c["dv"] >= cut)).sum()) for n, c in D.items()}; S = {}
    for n, c in D.items():
        s = z if n == "ours" else dict(b=0, v=0); b, v = c["b"]-s["b"], c["v"]-s["v"]; k = (c["db"]*10**(.8*s["b"]) >= cut) & (c["dv"]*10**(.8*s["v"]) >= cut) & np.isfinite(b) & np.isfinite(v); S[n] = (b[k]-v[k], v[k], c["p"][k])
    print(f"\ndchi2 >= {cut}: without the zero-point step {raw}; with it {({n: len(x[0]) for n, x in S.items()})}")
    dd, jj = cKDTree(S["ours"][2]).query(S["rival"][2]); m = dd <= 1; print(f"  rival stars with one of ours within 1 px: {m.mean():.1%}; same stars (n {m.sum()}) colour spread at 19-20.5 / 20.5-21.3 / 21.3-22: "+" / ".join("ours %.3f rival %.3f" % (mad(S["ours"][0][jj[m & q]]), mad(S["rival"][0][m & q])) for q in [(S["rival"][1] >= a) & (S["rival"][1] < e) for a, e in ((19, 20.5), (20.5, 21.3), (21.3, 22))]))
    for n, (c, v, _) in S.items(): print(f"  {n}: clump colour/mag {np.round(cmd_mode(c, v), 2)}, spread {mad(c):.3f}, counts per half mag from 18.5 {np.histogram(v, np.arange(18.5, 24.1, .5))[0].tolist()}")
    ac, am = [np.concatenate([S[n][q] for n in S]) for q in (0, 1)]; xl, yl = np.percentile(ac, [1, 99]), np.percentile(am, [1, 99]); xp, yp = .12*np.ptp(xl), .06*np.ptp(yl); fig, ax = plt.subplots(1, 2, figsize=(9, 7.2), sharex=True, sharey=True)
    for a, (n, lab) in zip(ax, (("ours", "DECONVOLUTION  (this work, 4-run average)"), ("rival", "REFERENCE DECONVOLUTION  (l160 / l640)"))):
        c, v, _ = S[n]; a.scatter(c, v, s=7 if cut == 470 else 4, c="k", alpha=.45 if cut == 470 else .35, linewidths=0, rasterized=True); a.set_xlabel("F435W $-$ F555W"); a.set_title(lab, fontsize=10, loc="left", pad=20); a.text(0, 1.012, f"{len(c):,} stars    colour MAD {mad(c):.3f}", transform=a.transAxes, fontsize=8.5, color="0.3"); a.tick_params(direction="in", top=True, right=True)
    ax[0].set_ylabel("F555W"); ax[0].set_xlim(xl[0]-xp, xl[1]+xp); ax[0].set_ylim(yl[1]+yp, yl[0]-yp); fig.suptitle(f"M32 / HST ACS-HRC  --  colour-magnitude diagram   (matched-filter cut $\\Delta\\chi^2 \\geq {cut}$ in both filters)", fontsize=10)
    fig.text(.5, .008, "Both panels on the reference's zero points. The magnitude axis is INSTRUMENTAL (~4.4 mag offset: EXPTIME is one exposure of a mosaic).", ha="center", va="bottom", fontsize=7, color="0.4"); fig.tight_layout(rect=(0, .02, 1, .98)); fig.savefig(H/f"cmd_updated_{cut}.png", dpi=180); plt.close(fig)
