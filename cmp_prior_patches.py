#!/usr/bin/env python3
"""Side-by-side patches: in-band (f435w) vs out-of-band (f555w) prior, same data.

Both arms are byte-identical apart from --ckpt (and the --split-norms the
out-of-band arm needs to keep the data in its own flux domain), so the CHECKPOINT
is the only variable. Same patches, same PSF, same schedule, same seed.

Scored the way the project scores everything: concentration and the zero floor
are MATCHED to the truth, not minimised (CLAUDE.md 6.2 trap 1).
"""
import numpy as np, os, json, argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from red_pnp_deconvolve import TorchNorm

ML = os.environ.get("ML_DECON", "/home/alex/noir_ml/global/ml-decon")

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default=f"{ML}/data/m32_sim_f435w_p128")
ap.add_argument("--arms", nargs="+", default=["sim435_new_proper:f435w prior (in band)",
                                              "sim435_xband_f555w:f555w prior (out of band)"])
ap.add_argument("--out", default="cmp_prior_f435w.png")
ap.add_argument("--zoom", type=int, default=48, help="side of the zoom inset, px")
a = ap.parse_args()

norm = json.load(open(f"{a.data_dir}/norm.json"))


def decode(z, key):
    """asinh z -> physical flux, using the dataset's own constants.

    BUG, found 2026-09-16: this used to compute beta*sinh(z*max(|lo_s|,|hi_s|)),
    which is NOT the transform. TorchNorm is the authority and it maps
    z -> median + beta*sinh(z*(hi_s - lo_s) + lo_s), i.e. the span is hi-lo and
    there is an OFFSET, so z=0 is not the median. Both `ideal` norms here have
    lo_s = 0, where the two expressions coincide -- so every truth and
    reconstruction number this script has printed is unaffected. The `observed`
    norm has lo_s = -2.08, so only the observed panel and the
    "observed (no deconvolution)" row were wrong (z=0 decoded to 207 instead of
    22 on F435W).
    """
    return TorchNorm(norm[key]).inverse(torch.from_numpy(np.asarray(z))).numpy()


obs = decode(np.load(f"{a.data_dir}/val_observed.npy")[:4, 0], "observed")
tru = decode(np.load(f"{a.data_dir}/val_ideal.npy")[:4, 0], "ideal")

arms = []
for spec in a.arms:
    d, lab = spec.split(":", 1)
    r = np.load(f"{d}/val_recon.npy")
    arms.append((lab, r[:4, 0] if r.ndim == 4 else r[:4], d))


def truth_threshold(t, nsig=5.0):
    """The cut EVERY arm is detected at.

    Thresholding each image on its own background is CLAUDE.md 6.2 trap 2: a
    reconstruction that emits mostly exact zeros collapses its own sigma and
    awards itself a deeper cut. On this truth (94.5% zeros) the clip empties
    out entirely, so take the scale from the NON-ZERO pixels.
    """
    f = t[t > 0].ravel()
    if f.size < 16:
        return 0.0
    for _ in range(5):
        m, s = np.median(f), f.std()
        keep = np.abs(f - m) < 3 * s
        if keep.sum() < 16:
            break
        f = f[keep]
    return float(np.median(f) + nsig * f.std())


def conc(img, thr, n=7):
    """centre pixel / 7x7 sum, over peaks above the TRUTH's threshold"""
    v = img
    h = n // 2
    out = []
    c = v[1:-1, 1:-1]
    ok = np.ones_like(c, bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                ok &= c >= v[1 + dy:v.shape[0] - 1 + dy, 1 + dx:v.shape[1] - 1 + dx]
    ys, xs = np.where((c > thr) & ok)
    for y, x in zip(ys + 1, xs + 1):
        if h <= y < v.shape[0] - h and h <= x < v.shape[1] - h:
            box = v[y - h:y + h + 1, x - h:x + h + 1]
            if box.sum() > 0:
                out.append(v[y, x] / box.sum())
    return float(np.median(out)) if out else np.nan, len(out)


def stretch(x, ref):
    """asinh display stretch keyed to the TRUTH's scale so panels are comparable"""
    b = np.percentile(ref[ref > 0], 60) if (ref > 0).any() else 1.0
    return np.arcsinh(np.maximum(x, 0) / max(b, 1e-9))


ncol = 2 + len(arms)
fig, axes = plt.subplots(4, ncol, figsize=(3.1 * ncol, 12.4))
cols = ["observed (blurred)", "truth"] + [l for l, _, _ in arms]

vmaxes = []
for i in range(4):
    s = stretch(tru[i], tru[i])
    vmaxes.append(np.percentile(s, 99.8))

for i in range(4):
    thr_i = truth_threshold(tru[i])
    panels = [obs[i], tru[i]] + [r[i] for _, r, _ in arms]
    for j, (p, title) in enumerate(zip(panels, cols)):
        ax = axes[i, j]
        s = stretch(p, tru[i])
        ax.imshow(s, cmap="magma", vmin=0, vmax=vmaxes[i], origin="lower",
                  interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        if i == 0:
            ax.set_title(title, fontsize=11, pad=8)
        if j == 0:
            ax.set_ylabel(f"patch {i}", fontsize=10)
        if j >= 2:
            cc, npk = conc(p, thr_i)
            fr = p.sum() / tru[i].sum()
            zf = 100.0 * (p <= 0).mean()
            ax.text(0.03, 0.97, f"conc {cc:.3f}\nflux {fr:.2f}x\nzero {zf:.0f}%",
                    transform=ax.transAxes, va="top", ha="left", fontsize=8,
                    color="white", family="monospace",
                    bbox=dict(fc="black", alpha=0.55, ec="none", pad=2))
        elif j == 1:
            cc, npk = conc(p, thr_i)
            zf = 100.0 * (p <= 0).mean()
            ax.text(0.03, 0.97, f"conc {cc:.3f}\n(target)\nzero {zf:.0f}%",
                    transform=ax.transAxes, va="top", ha="left", fontsize=8,
                    color="#8ef", family="monospace",
                    bbox=dict(fc="black", alpha=0.55, ec="none", pad=2))

fig.suptitle("F435W sim patches -- identical ADMM (200 iters, 4 denoise steps, "
             "rho 0.1x1.05), only the PRIOR differs", fontsize=12, y=0.997)
fig.tight_layout(rect=[0, 0, 1, 0.985])
fig.savefig(a.out, dpi=125)
print("wrote", a.out)

# ---- pooled numbers, the thing to actually quote -------------------------
print()
print("=" * 78)
print("POOLED OVER THE 4 PATCHES  (match the truth, do not minimise)")
print("=" * 78)
THR = [truth_threshold(t) for t in tru]
def pooled(stack):
    vals = [conc(im, th)[0] for im, th in zip(stack, THR)]
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.median(vals)) if vals else np.nan
tc = pooled(tru)
print(f"  {'arm':34s} {'conc':>7s} {'flux/truth':>11s} {'zero%':>7s} {'int rmse':>10s}")
print(f"  {'TRUTH':34s} {tc:7.3f} {1.0:11.3f} {100.0*(tru<=0).mean():7.2f} {0.0:10.1f}")
print(f"  {'observed (no deconvolution)':34s} "
      f"{pooled(obs):7.3f} "
      f"{obs.sum()/tru.sum():11.3f} {100.0*(obs<=0).mean():7.2f} "
      f"{np.sqrt(((obs-tru)**2).mean()):10.1f}")
for lab, r, d in arms:
    cc = pooled(r)
    m = r[:, 8:-8, 8:-8]; t = tru[:, 8:-8, 8:-8]
    print(f"  {lab:34s} {cc:7.3f} {r.sum()/tru.sum():11.3f} "
          f"{100.0*(r<=0).mean():7.2f} {np.sqrt(((m-t)**2).mean()):10.1f}")
