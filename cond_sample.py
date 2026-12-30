"""
cond_sample.py

Standalone conditional generation: blurry patch in, sharp patch out, by
sampling p(sharp | blurry) from the trained conditional diffusion model.

There is NO optimization here -- no PSF operator, no ||y - Ax||^2 data term,
no PnP loop. The reverse diffusion chain is run conditioned on the blurry
frame, and the result is a posterior sample of the sharp image. This is the
configuration that measured 90.9% completeness / 4.3% spurious / peak 1.06x
on grid_00002, better than any optimization-based method on the same data.

Why it beats the optimizers: they must INVERT psf_true, which passes only ~2%
of mid-frequency power, so the information is not in the data to recover. The
conditional model never inverts anything -- it learned the blurry->sharp
mapping from the training pairs and supplies the missing high frequencies
from the learned distribution.

  ** The corollary matters for science claims: those high frequencies are
     GENERATED, not measured. Use --n-samples > 1 to get the posterior mean
     and a per-pixel standard deviation; regions with high variance are
     prior-driven, not constrained by the data (the hallucination metric
     from Spagnoletti et al. 2024). **

The model also bakes in the PSF and flux ratio it trained on, so it will not
transfer to a different telescope PSF without retraining on matching pairs.

Usage:
  python cond_sample.py --patch grid_00002_original.fits --guidance 1.5
  python cond_sample.py --patch grid_00002_original.fits --n-samples 16   # +std map
  python cond_sample.py --n-patches 10                                    # medians
"""

import argparse
import glob
import os

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm

from astropy.io import fits
from scipy.ndimage import maximum_filter, center_of_mass

from cond_denoiser import ConditionalDenoiser


# ----------------------------------------------------------------------------
# metrics (self-contained)
# ----------------------------------------------------------------------------
def sig_std(a, iters=5, k=3.0):
    a = np.asarray(a, np.float64).ravel().copy()
    for _ in range(iters):
        m, s = np.median(a), np.std(a)
        keep = np.abs(a - m) < k * s
        if keep.sum() in (0, a.size):
            break
        a = a[keep]
    return float(np.std(a))


def detect(img, nsigma=5.0, box=5, edge=4):
    med = np.median(img)
    thr = med + nsigma * sig_std(img)
    peaks = (img == maximum_filter(img, size=box)) & (img > thr)
    H, W = img.shape
    r = box // 2
    out = []
    for y0, x0 in zip(*np.where(peaks)):
        if x0 < edge or x0 >= W - edge or y0 < edge or y0 >= H - edge:
            continue
        st = np.clip(img[y0 - r:y0 + r + 1, x0 - r:x0 + r + 1] - med, 0, None)
        if st.sum() <= 0:
            out.append((x0, y0)); continue
        cy, cx = center_of_mass(st)
        out.append((x0 - r + cx, y0 - r + cy))
    return np.asarray(out, dtype=float)


def match(t_xy, r_xy, radius=2.5):
    pairs, used = [], set()
    for i, t in enumerate(t_xy):
        if len(r_xy) == 0:
            break
        d = np.hypot(r_xy[:, 0] - t[0], r_xy[:, 1] - t[1])
        j = int(np.argmin(d))
        if d[j] <= radius and j not in used:
            pairs.append((i, j)); used.add(j)
    return pairs


def concentration(img, r=3):
    out = []
    H, W = img.shape
    for x, y in detect(img):
        xi, yi = int(round(x)), int(round(y))
        if r <= xi < W - r and r <= yi < H - r:
            st = img[yi - r:yi + r + 1, xi - r:xi + r + 1]
            if st.sum() > 0:
                out.append(st[r, r] / st.sum())
    return float(np.median(out)) if out else np.nan


def show(ax, img, title):
    lw = max(sig_std(img), 1e-30)
    ax.imshow(img, origin="lower", cmap="gray",
              norm=AsinhNorm(linear_width=lw, vmin=float(img.min()),
                             vmax=float(img.max())))
    ax.set_title(title, fontsize=10)
    ax.axis("off")


# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default="checkpoints_cond_diffusion/best.pt")
    p.add_argument("--blurry-dir", default="patches/blurry/fits")
    p.add_argument("--sharp-dir", default="patches/sharp/fits")
    p.add_argument("--patch", default="grid_00002_original.fits")
    p.add_argument("--n-patches", type=int, default=1,
                   help=">1: run the first N patches and report medians")
    p.add_argument("--steps", type=int, default=200,
                   help="reverse-diffusion steps (DDIM)")
    p.add_argument("--eta", type=float, default=0.0,
                   help="0 = deterministic DDIM; 1 = ancestral DDPM")
    p.add_argument("--guidance", type=float, default=1.5,
                   help="classifier-free guidance weight; 0 disables. "
                        "1.5 measured best (needs --p-uncond>0 at training)")
    p.add_argument("--n-samples", type=int, default=1,
                   help=">1: output the posterior MEAN and write a per-pixel "
                        "std map (prior-driven regions = high std)")
    p.add_argument("--match-radius", type=float, default=2.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default="cond_sample_out")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    d = ConditionalDenoiser(args.ckpt)
    print(f"[model] {args.ckpt}  T={d.T}  flux_ratio={d.flux_ratio:.4f}  "
          f"p_uncond={d.p_uncond}")
    if args.guidance > 0 and d.p_uncond <= 0:
        print("[warn] --guidance needs a checkpoint trained with --p-uncond>0; "
              "disabling")
        args.guidance = 0.0

    if args.n_patches > 1:
        names = [os.path.basename(f) for f in sorted(
            glob.glob(os.path.join(args.blurry_dir, "grid_*_original.fits")))]
        names = [n for n in names
                 if os.path.exists(os.path.join(args.sharp_dir, n))][:args.n_patches]
    else:
        names = [args.patch]

    print(f"\nsampling: steps={args.steps} eta={args.eta} "
          f"guidance={args.guidance} n_samples={args.n_samples}")
    print(f"{'patch':<28}{'conc':>7}{'compl':>8}{'spur':>8}"
          f"{'max/tru':>9}{'flux':>7}{'RMSE':>10}")
    rows = []
    for name in names:
        y = fits.getdata(os.path.join(args.blurry_dir, name)).astype(np.float64)
        truth = fits.getdata(os.path.join(args.sharp_dir, name)).astype(np.float64)

        samples = [d.sample(y, steps=args.steps, eta=args.eta,
                            guidance=args.guidance, seed=args.seed + k)
                   for k in range(args.n_samples)]
        x = np.mean(samples, axis=0) if args.n_samples > 1 else samples[0]
        std = np.std(samples, axis=0) if args.n_samples > 1 else None

        t_xy, r_xy = detect(truth), detect(x)
        pr = match(t_xy, r_xy, args.match_radius)
        sl = np.s_[4:-4, 4:-4]
        row = dict(name=name,
                   conc=concentration(x),
                   comp=len(pr) / max(len(t_xy), 1),
                   spur=(len(r_xy) - len(pr)) / max(len(r_xy), 1),
                   mx=x.max() / max(truth.max(), 1e-30),
                   flux=x[sl].sum() / max(truth[sl].sum(), 1e-30),
                   rmse=float(np.sqrt(np.mean((x - truth)[sl] ** 2))))
        rows.append(row)
        print(f"{name:<28}{row['conc']:7.3f}{row['comp']:8.1%}{row['spur']:8.1%}"
              f"{row['mx']:9.3f}{row['flux']:7.3f}{row['rmse']:10.2e}", flush=True)

        base = os.path.splitext(name)[0]
        fits.PrimaryHDU(x.astype(np.float32)).writeto(
            os.path.join(args.out_dir, f"{base}_cond.fits"), overwrite=True)
        if std is not None:
            fits.PrimaryHDU(std.astype(np.float32)).writeto(
                os.path.join(args.out_dir, f"{base}_cond_std.fits"),
                overwrite=True)

        n = 4 if std is not None else 3
        fig, ax = plt.subplots(1, n, figsize=(4.4 * n, 4.4))
        show(ax[0], y, "blurry input y")
        show(ax[1], x, f"conditional sample\n{row['comp']:.1%} complete, "
                       f"peak {row['mx']:.2f}x")
        show(ax[2], truth, "true sharp")
        if std is not None:
            show(ax[3], std, f"per-pixel std ({args.n_samples} samples)\n"
                             "high = prior-driven")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out_dir, f"{base}_cond.png"), dpi=135)
        plt.close(fig)

    if len(rows) > 1:
        print(f"\n=== median over {len(rows)} patches ===")
        for k in ("conc", "comp", "spur", "mx", "flux", "rmse"):
            print(f"  {k:6s} {np.median([r[k] for r in rows]):.4g}")
    print(f"\nWrote {args.out_dir}/")


if __name__ == "__main__":
    main()
