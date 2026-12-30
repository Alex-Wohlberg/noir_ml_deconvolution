"""figure.py: the m32 version of the 'M31 sim trained' slide. Everything is measured against the KNOWN star list of a simulated m32 field."""
from score import *
import glob, csv; import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "/home/alex/noir_ml/global/ml-decon/evaluation/crowding_pred"); import crowding; from fit_completeness import completeness_model
from crowding_check import psf_fwhm_px
OUT = H/"figures"; OUT.mkdir(exist_ok=True); T = truth(F); tx, ty, tv = T; VMAX = 24.0; S5 = ZP-2.5*np.log10(5*SIG1)
full = lambda a: (lambda z: ([z.__setitem__(np.s_[i:i+128, j:j+128], t) for (i, j), t in zip(TILES, a)], z)[1])(np.zeros((P, P)))
runs = sorted(glob.glob(str(H/"cache/ours_sim_?.npy"))); ours = full(np.mean([np.load(r) for r in runs], 0)); riv = np.load(H/"cache/rival.npy"); psf = np.load(H/"cache/psffit.npy"); print(len(runs), "solves averaged")
C = {"PSF fitting": psf, "This work (diffusion prior)": image_cat(ours), "Lucy-Richardson": image_cat(riv)}; A, B_, L_ = C
ST = {A: ("#e87ba4", "^"), B_: ("#2a78d6", "o"), L_: ("#008300", "s")}
# ---- crowding error predicted from the true counts at the resolution of the observed image
area = len(TILES)*120*120; k = inside(F["x"], F["y"]); mb = np.arange(17.125, 28, .25); lf = np.histogram(F["v"][k], np.arange(17, 28.01, .25))[0].astype(float); g = lf > 0; fw = psf_fwhm_px(str(M/"psf_m32v_v2_centred.fits"))
sig = crowding.compCrowdError(mb[g], lf[g], fw, lumAreaArcsec=area); pk = int(np.argmax(sig))+1; mb, sig = mb[g][:pk], sig[:pk]; g = np.ones(pk, bool)      # past its peak the formula turns over and means nothing
pc = np.clip(completeness_model(sig, .5, .2359, .1238), 0, 1); print(f"PSF FWHM {fw:.2f} px; predicted 50% completeness at F555W {np.interp(-.5, -pc, mb[g]):.2f}")
r = {m: evaluate(c, T, vmax=VMAX+.5) for m, c in C.items()}; mid = (BINS[:-1]+BINS[1:])/2; q = [(tv >= a) & (tv < a+.5) for a in BINS[:-1]]
use = [i for i in range(len(mid)) if BINS[i+1] <= VMAX and q[i].sum() >= 15]; X = mid[use]; rng = np.random.default_rng(0); rows = []
def boot(f, n=200): return np.std([f(rng.integers(0, len(TILES), len(TILES))) for _ in range(n)])     # resample whole tiles
tid = {(i, j): a for a, (i, j) in enumerate(TILES)}; tile = np.array([tid[int(round(y))//128*128, int(round(x))//128*128] for x, y in zip(tx, ty)]); per = [np.flatnonzero(tile == t) for t in range(len(TILES))]
val = {}
for m in C:
    d, s, e, c, ce, b = r[m]["dm"], [], [], [], [], []
    for i in use:
        w = [p[q[i][p]] for p in per]; S = lambda t, w=w: mad((lambda z: z[np.isfinite(z)])(d[np.concatenate([w[a] for a in t])])); K = lambda t, w=w: comp(r[m], np.concatenate([w[a] for a in t])); a = np.arange(len(TILES)); s.append(S(a)); e.append(boot(S)); c.append(K(a)); ce.append(boot(K)); b.append(np.nanmedian(d[q[i]]))
    val[m] = [np.array(z) for z in (s, e, c, ce, b)]
both = {}      # scatter on the SAME stars: found by PSF fitting and by us
for i in use:
    w = q[i] & np.isfinite(r[A]["dm"]) & np.isfinite(r[B_]["dm"]); both[i] = (w.sum(), mad(r[A]["dm"][w]), mad(r[B_]["dm"][w]))
print("\nF555W        true | "+" | ".join(f"{m[:16]:16s} complete      scatter       bias" for m in C)+" | predicted sigma, completeness | same stars: n, PSF fit, ours")
for a, i in enumerate(use):
    ps, pq = [np.interp(mid[i], mb[g], z, right=np.nan) for z in (sig, pc)]; print(f"{BINS[i]:.1f}-{BINS[i+1]:.1f} {q[i].sum():6d} | "+" | ".join(f"{'':10s}{val[m][2][a]:.3f}+-{val[m][3][a]:.3f}  {val[m][0][a]:.3f}+-{val[m][1][a]:.3f} {val[m][4][a]:+.3f}" for m in C)+f" | {ps:.3f} {pq:.3f} | {both[i][0]} {both[i][1]:.3f} {both[i][2]:.3f}")
    rows.append(dict(mag=mid[i], n_true=int(q[i].sum()), predicted_sigma=ps, predicted_completeness=pq, n_same=both[i][0], same_psf=both[i][1], same_ours=both[i][2], **{f"{k}_{n}": val[m][z][a] for m, k in zip(C, ("psffit", "ours", "rival")) for z, n in enumerate(("scatter", "scatter_err", "complete", "complete_err", "bias"))}))
w = csv.DictWriter(open(OUT/"table.csv", "w", newline=""), rows[0]); w.writeheader(); w.writerows(rows)
print("\nReal and false sources"); nt = int((tv < S5).sum())
for lab, kw in ((f"all brighter than F555W {S5:.2f} (5 sigma)", dict(vmax=S5)), ("all brighter than 24.5", dict(vmax=24.5)), (f"equal lists, {min(len(c[inside(c[:, 0], c[:, 1])]) for c in C.values())} brightest each", dict(n=min(len(c[inside(c[:, 0], c[:, 1])]) for c in C.values())))):
    print(" ", lab, f"(true stars brighter than 5 sigma: {nt})")
    for m, c in C.items():
        z = evaluate(c, T, **kw); p = (tv >= 22) & (tv < S5); K = lambda t: comp(z, np.concatenate([per[a][p[per[a]]] for a in t])); print(f"    {m:34s} {z['n']:5d} sources: {z['real']:5d} real, {z['n']-z['real']:5d} false ({z['real']/z['n']:.1%} real); complete at 22-{S5:.1f}: {K(np.arange(len(TILES))):.3f}+-{boot(K):.3f}; zero point {z['zp']:+.3f}")
# ---- figure
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "0.9", "grid.linewidth": .6}); GR = "0.35"
def panels(axs, picks):
    n = 64
    for a, (t, dy, dx) in enumerate(picks):
        i, j = TILES[t]; i, j = i+dy, j+dx; pts = np.zeros((n, n)); w = [(x, y, f) for x, y, f in psf if i-.5 <= y < i+n-.5 and j-.5 <= x < j+n-.5]
        for x, y, f in w: pts[int(round(y))-i, int(round(x))-j] += f
        cut = np.s_[i:i+n, j:j+n]; o = F["obs"][1][cut]; lo, hi = np.percentile(o, [1, 99.7]); axs[a, 0].imshow(o, cmap="gray", vmin=lo, vmax=hi, origin="lower")
        for b, im in ((1, pts), (2, ours[cut]), (3, F["ideal"][1][cut])): axs[a, b].imshow(np.arcsinh(np.maximum(im, 0)/SIG1), cmap="gray", vmin=0, vmax=np.arcsinh(40), origin="lower")
        for b in range(4): axs[a, b].set_xticks([]); axs[a, b].set_yticks([]); axs[a, b].grid(False); [s.set_visible(False) for s in axs[a, b].spines.values()]
    for b, t in enumerate(("Observed", "PSF fitting", "This work", "Truth")): axs[0, b].set_title(t, fontsize=10)
def err(ax):
    ax.plot(mb[g][sig > 0], sig[sig > 0], color=GR, lw=1.8, ls="--", label=f"Predicted for the observed image ({fw:.1f} px)")
    for m in C: v = val[m]; ok = v[2] >= .5; ax.errorbar(X[ok], v[0][ok], v[1][ok], color=ST[m][0], marker=ST[m][1], ms=5, lw=1.8, label=m)
    ax.set_yscale("log"); ax.set_xlim(19, VMAX); ax.set_ylim(.008, 1); ax.set_ylabel("Photometric error (mag)"); ax.set_title("Crowding error", loc="left"); ax.legend(frameon=False, fontsize=8)
def cmpl(ax):
    ax.plot(mb[g], pc, color=GR, lw=1.8, ls="--")
    for m in C: v = val[m]; ax.errorbar(X, v[2], v[3], color=ST[m][0], marker=ST[m][1], ms=5, lw=1.8)
    ax.axhline(.5, color="0.6", lw=.8); ax.set_xlim(19, VMAX); ax.set_ylim(0, 1.03); ax.set_ylabel("Completeness"); ax.set_xlabel("F555W magnitude"); ax.set_title("Share of the true stars found", loc="left")
E2 = np.arange(18.5, 25.01, .25); H0 = np.histogram(F["v"][k], E2)[0]; H1 = {}
for m, c in C.items(): z = c[inside(c[:, 0], c[:, 1]) & (c[:, 2] > 0)]; H1[m] = np.histogram(ZP-2.5*np.log10(z[:, 2])-r[m]["zp"], E2)[0]
def lum(ax):
    ax.stairs(H0, E2, color="black", lw=2, label="True star list", baseline=None)
    for m in C: ax.stairs(H1[m], E2, color=ST[m][0], lw=1.6, label=m, baseline=None)
    ax.set_yscale("log"); ax.set_ylim(1, None); ax.set_xlabel("F555W magnitude"); ax.set_ylabel("Stars per 0.25 mag"); ax.set_title("Luminosity function", loc="left"); ax.axvline(S5, color="0.6", lw=.8, ls=":"); ax.legend(frameon=False, fontsize=8, loc="upper left")
def ratio(ax):
    ax.axhline(1, color="black", lw=1.5); ax.axvline(S5, color="0.6", lw=.8, ls=":"); s = E2 >= 20
    for m in C: ax.stairs((H1[m]/np.maximum(H0, 1))[s[:-1]], E2[s], color=ST[m][0], lw=1.6, baseline=None)
    ax.set_yscale("log"); ax.set_ylim(.1, 4); ax.set_yticks([.1, .2, .5, 1, 2, 4], ["0.1", "0.2", "0.5", "1", "2", "4"]); ax.minorticks_off(); ax.set_xlabel("F555W magnitude"); ax.set_ylabel("Counts / true counts"); ax.set_title("Counts relative to the true list", loc="left"); ax.text(S5-.05, .11, "5 sigma ", ha="right", fontsize=8, color=GR)
picks = [(t, 32, 32) for t in (1, 7, 13, 20, 27)]      # fixed before our result existed
fig = plt.figure(figsize=(15, 8.6)); gs = fig.add_gridspec(2, 3, width_ratios=(1.42, 1, 1), wspace=.24, hspace=.32, left=.02, right=.985, top=.9, bottom=.07); panels(gs[:, 0].subgridspec(5, 4, wspace=.04, hspace=.04).subplots(), picks)
for f, c in ((err, gs[0, 1]), (cmpl, gs[1, 1]), (lum, gs[0, 2]), (ratio, gs[1, 2])): f(fig.add_subplot(c))
fig.suptitle("M32, simulated field with a known star list (F555W)", x=.02, ha="left", fontsize=14); fig.savefig(OUT/"m32_benchmark.png", dpi=150); plt.close(fig)
for n, f, s in (("crowding_error", err, (5.2, 4)), ("completeness", cmpl, (5.2, 4)), ("luminosity_function", lum, (5.2, 4)), ("counts_ratio", ratio, (5.2, 4))): fig, ax = plt.subplots(figsize=s, constrained_layout=True); f(ax); fig.savefig(OUT/f"{n}.pdf"); plt.close(fig)
fig, ax = plt.subplots(5, 4, figsize=(7, 9), constrained_layout=True); panels(ax, picks); fig.savefig(OUT/"patches.pdf", dpi=200); plt.close(fig); np.savez(H/"cache/cats.npz", **{k: v for k, v in zip(("psffit", "ours", "rival"), C.values())})
