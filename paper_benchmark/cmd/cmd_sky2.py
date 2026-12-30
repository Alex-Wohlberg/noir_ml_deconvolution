"""cmd_sky2.py build new|old ; cmd_sky2.py draw     CMD of the retrained network (cmd_sky2_cross) and the present one (cmd_xb_cross), both the
average of runs 10 and 11, beside the rival's images. Method = cmd_updated.py: same detection, 3x3 light, our zero points put on the rival's, then the cut."""
import sys, json; from pathlib import Path; from types import SimpleNamespace as NS; H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parents[1]))
import numpy as np, cmd_forced as C; from scipy.spatial import cKDTree
R = Path("/home/alex/noir_ml/results/cmd_fullframe"); O = H/"sky2"; mad = lambda a: 1.4826*np.median(abs(a-np.median(a)))
if sys.argv[1] == "build":
    n = sys.argv[2]; base = {"new": "cmd_sky2_cross", "old": "cmd_xb_cross"}[n]
    for b in C.BANDS: (O/n/b).mkdir(parents=True, exist_ok=True); np.save(O/n/b/"val_recon.npy", np.mean([np.load(R/f"{base}{r}/{b}/val_recon.npy").astype(float) for r in ("_s10", "_s11")], 0))
    _, cat, _ = C.build(NS(run_dir=O/n, data_prefix="m32_fullj_sc", with_observed=False, nsigma=4., edge=4)); np.savez(O/f"cat_{n}.npz", **cat); sys.exit()
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from cmd_two_band import cmd_mode
P = {b: json.loads((C.ML/f"data/m32_fullj_sc_{b}/meta.json").read_text())["photometry"] for b in C.BANDS}
def load(f, key):
    c = np.load(O/f, allow_pickle=True)[key].item() if np.load(O/f, allow_pickle=True)[key].dtype == object else np.load(O/f)[key]
    mag = lambda k, b: -2.5*np.log10(np.where(c[k] > 0, c[k], np.nan)/P[b]["exptime"])+P[b]["stmag_zp"]
    return dict(p=np.c_[c["x"], c["y"]], b=mag("cb", "f435w"), v=mag("cv", "f555w"), db=c["db"].copy(), dv=c["dv"].copy())
D = dict(new=load("cat_new.npz", "ours"), old=load("cat_old.npz", "ours"), rival=load("cat_new.npz", "rival")); r = D["rival"]; Z = {"rival": dict(b=0., v=0.)}
for n in ("new", "old"):
    o = D[n]; d, j = cKDTree(o["p"]).query(r["p"]); g = (d <= 1) & (r["v"] > 19) & (r["v"] < 21) & np.isfinite(r["b"]) & np.isfinite(o["b"][j]) & np.isfinite(o["v"][j]); Z[n] = {k: float(np.median(o[k][j[g]]-r[k][g])) for k in "bv"}; print(n, "zero point minus the rival's:", {k: round(x, 3) for k, x in Z[n].items()})
LAB = dict(new="RETRAINED on the corrected sky", old="PRESENT network", rival="REFERENCE DECONVOLUTION (l160 / l640)")
for cut in (470, 100):
    S = {}; print(f"\ndchi2 >= {cut}")
    for n, c in D.items():
        s = Z[n]; b, v = c["b"]-s["b"], c["v"]-s["v"]; k = (c["db"]*10**(.8*s["b"]) >= cut) & (c["dv"]*10**(.8*s["v"]) >= cut) & np.isfinite(b) & np.isfinite(v); S[n] = (b[k]-v[k], v[k], c["p"][k])
    for n, (c, v, p) in S.items():
        d, j = cKDTree(p).query(S["rival"][2]); m = d <= 1; w = m & (S["rival"][1] < 19); dv, dc = v[j[w]]-S["rival"][1][w], c[j[w]]-S["rival"][0][w]
        print(f"  {n}: {len(c)} stars, clump colour/mag {np.round(cmd_mode(c, v), 2)}, spread {mad(c):.3f}; same star as rival {m.mean():.1%}; rival stars <19 matched {w.sum()}/{(S['rival'][1] < 19).sum()}, of these F555W off by >0.3 mag: {(abs(dv) > .3).sum()}, colour off by >0.2: {(abs(dc) > .2).sum()}; counts per half mag from 18.5 {np.histogram(v, np.arange(18.5, 24.1, .5))[0].tolist()}")
    ac, am = [np.concatenate([S[n][q] for n in S]) for q in (0, 1)]; xl, yl = np.percentile(ac, [1, 99]), np.percentile(am, [.1, 99]); xp, yp = .12*np.ptp(xl), .06*np.ptp(yl); fig, ax = plt.subplots(1, 3, figsize=(13.2, 7.2), sharex=True, sharey=True)
    for a, n in zip(ax, S):
        c, v, _ = S[n]; a.scatter(c, v, s=7 if cut == 470 else 4, c="k", alpha=.45 if cut == 470 else .35, linewidths=0, rasterized=True); a.set_xlabel("F435W $-$ F555W"); a.set_title(LAB[n], fontsize=10, loc="left", pad=20); a.text(0, 1.012, f"{len(c):,} stars    colour MAD {mad(c):.3f}", transform=a.transAxes, fontsize=8.5, color="0.3"); a.tick_params(direction="in", top=True, right=True)
    ax[0].set_ylabel("F555W"); ax[0].set_xlim(xl[0]-xp, xl[1]+xp); ax[0].set_ylim(yl[1]+yp, yl[0]-yp); fig.suptitle(f"M32 / HST ACS-HRC  --  colour-magnitude diagram   ($\\Delta\\chi^2 \\geq {cut}$ in both filters; both networks: average of the same 2 seeds)", fontsize=10)
    fig.text(.5, .008, "All panels on the reference's zero points. The magnitude axis is INSTRUMENTAL (~4.4 mag offset: EXPTIME is one exposure of a mosaic).", ha="center", va="bottom", fontsize=7, color="0.4"); fig.tight_layout(rect=(0, .02, 1, .98)); fig.savefig(O/f"cmd_sky2_{cut}.png", dpi=170); plt.close(fig)
