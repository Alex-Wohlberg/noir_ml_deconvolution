"""
m32_prior_domain_check.py

Decide (and justify) the ONE number needed to drive the UNCONDITIONAL
flat_cnn prior on m32: the scale s that maps m32 dataset flux into the flux
domain flat_cnn_stars_v3 was trained in.

Why a scale is needed at all
----------------------------
The two priors live in different flux domains, and neither is "physical":

  flat_cnn (unconditional, checkpoints/flat_cnn_stars_v3_best.pt)
      trained on mycode/patches/sharp_patches.npy, i.e. m31bK100 min-max
      normalized as a whole frame. Its asinh constants are
          b = 1.5 * sigma(sharp background),  A = asinh(p99.9(BLURRY)/b)
      and in THAT pipeline blurry = 22.8 * (k * sharp) + sky, so A is
      anchored 22.8x above the sharp data the prior actually denoises.

  m32 dataset (data/m32_klong_nosky)
      ml-decon gen_data.py: observed is mapped into the IDEAL's photometric
      units by (observed - sky)/gain before any asinh, so observed and ideal
      share one flux scale and blurry/sharp ~ 1, not 22.8.

So a scale fitted from the OBSERVED bright end (which is what
--match-flux does for the conditional path) inherits that 22.8x and is wrong
by exactly that factor for a prior that denoises SHARP images. This script
prints every candidate anchor side by side so the choice is visible rather
than assumed, and reports the z-histogram each one produces against the
training z-histogram -- the only thing the network actually sees.

Run:
    python m32_prior_domain_check.py
"""
import json
import math
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/alex/noir_ml/mycode")
from red_pnp_deconvolve import TorchNorm, load_kernel, make_otf   # noqa: E402

DATA = "/home/alex/noir_ml/global/ml-decon/data/m32_klong_nosky"
PATCHES = "/home/alex/noir_ml/mycode/patches"
TRANSFORM = "/home/alex/noir_ml/mycode/checkpoints/flat_cnn_stars_v3_transform.json"
PSF = "/home/alex/noir_ml/mycode/psf_klong_epsf.fits"
NPATCH = 256


def sclip(a, iters=5, k=3.0):
    a = np.asarray(a).ravel().astype(np.float64).copy()
    for _ in range(iters):
        m, s = np.median(a), np.std(a)
        keep = np.abs(a - m) < k * s
        if keep.sum() == 0:
            break
        a = a[keep]
    return float(np.median(a)), float(np.std(a))


def line(tag, x):
    med, sd = sclip(x[:64])
    print(f"  {tag:22s} mean {x.mean():.5g}  clip(med {med:.4g}, std {sd:.4g})  "
          f"p99 {np.percentile(x, 99):.4g}  p99.9 {np.percentile(x, 99.9):.4g}  "
          f"max {x.max():.4g}  zeros {100 * (x == 0).mean():.1f}%")


def main():
    tr = json.load(open(TRANSFORM))
    b, A, z_ceil, z_floor = tr["b"], tr["A"], tr["z_ceil"], tr["z_floor"]

    # ---------------- the two domains, in flux ----------------
    n = json.load(open(f"{DATA}/norm.json"))
    obs_n, ide_n = TorchNorm(n["observed"]), TorchNorm(n["ideal"])
    o = np.asarray(np.load(f"{DATA}/val_observed.npy", mmap_mode="r")[:NPATCH]).copy()
    i = np.asarray(np.load(f"{DATA}/val_ideal.npy", mmap_mode="r")[:NPATCH]).copy()
    m32_obs = obs_n.inverse(torch.from_numpy(o)).numpy()
    m32_ide = ide_n.inverse(torch.from_numpy(i)).numpy()

    sharp = np.asarray(np.load(f"{PATCHES}/sharp_patches.npy", mmap_mode="r")[:4000])
    blurry = np.asarray(np.load(f"{PATCHES}/blurry_patches.npy", mmap_mode="r")[:4000])

    print("FLUX DOMAINS")
    print(" m31 patches (what flat_cnn v3 was trained on):")
    line("sharp  (prior input)", sharp)
    line("blurry (A anchor)", blurry)
    print(f"    blurry/sharp total flux = {blurry.sum() / sharp.sum():.3f}"
          f"   <- the 22.8x min-max artifact baked into A")
    print(f" m32 {DATA.split('/')[-1]} (val, {NPATCH} patches):")
    line("observed", m32_obs)
    line("ideal (truth)", m32_ide)

    # forward model, measured: observed ~ gain * (K * ideal) + sky
    K = make_otf(load_kernel(PSF), (64, 64), torch.device("cpu"))
    Ax = torch.fft.irfft2(K * torch.fft.rfft2(torch.from_numpy(m32_ide)),
                          s=(64, 64)).numpy()
    X, Y = Ax.reshape(NPATCH, -1), m32_obs.reshape(NPATCH, -1)
    des = np.stack([X.ravel(), np.ones(X.size)], 1)
    (gain, sky), *_ = np.linalg.lstsq(des, Y.ravel(), rcond=None)
    res = (np.linalg.norm(Y.ravel() - (gain * X.ravel() + sky))
           / np.linalg.norm(Y.ravel()))
    per = np.array([np.linalg.lstsq(np.stack([X[j], np.ones(X.shape[1])], 1),
                                    Y[j], rcond=None)[0] for j in range(NPATCH)])
    sat = float((m32_obs >= 0.999 * m32_obs.max()).mean())
    print(f"    forward model: observed = {gain:.4f} * (psf*ideal) + {sky:.3g}"
          f"   (residual {res:.4f}; per-patch gain median {np.median(per[:, 0]):.3f}, "
          f"5-95% {np.percentile(per[:, 0], 5):.3f}-{np.percentile(per[:, 0], 95):.3f})")
    print(f"    blurry/sharp total flux = {m32_obs.sum() / m32_ide.sum():.3f}"
          f"   |  saturated pixels (>=0.999*max) {100 * sat:.3f}%  "
          f"at flux {m32_obs.max():.4g}, truth max {m32_ide.max():.4g} "
          f"({m32_ide.max() / m32_obs.max():.0f}x the ceiling)")

    # ---------------- candidate scales ----------------
    _, sd_obs = sclip(m32_obs[:64])
    _, sd_blur = sclip(blurry[:200])
    cands = {
        "A-anchor (obs p99.9 -> b*sinh(A))":
            b * math.sinh(A) / np.percentile(m32_obs, 99.9),
        "obs background std -> m31 blurry std":
            sd_blur / sd_obs,
        "mean flux (obs/gain -> m31 sharp)":
            sharp.mean() / (m32_obs.mean() / gain),
        "ideal p99.9 -> m31 sharp p99.9 [oracle]":
            np.percentile(sharp, 99.9) / np.percentile(m32_ide, 99.9),
        "ideal mean -> m31 sharp mean [oracle]":
            sharp.mean() / m32_ide.mean(),
    }
    print("\nCANDIDATE SCALES  (m32 flux * s -> flat_cnn flux)")
    zs_train = np.clip(np.arcsinh(sharp / b) / A, z_floor, z_ceil)
    q = [50, 90, 99, 99.9, 100]
    print(f"  {'anchor':42s} {'s':>10s}   z-percentiles of the m32 TRUTH "
          f"under s  ({'/'.join(str(x) for x in q)})")
    print(f"  {'m31 sharp (TRAINING z, the target)':42s} {'':>10s}   "
          + " ".join(f"{v:6.3f}" for v in np.percentile(zs_train, q))
          + f"   above z_ceil {100 * (zs_train >= z_ceil).mean():.3f}%")
    for name, s in cands.items():
        z = np.clip(np.arcsinh(m32_ide * s / b) / A, z_floor, z_ceil)
        print(f"  {name:42s} {s:10.4g}   "
              + " ".join(f"{v:6.3f}" for v in np.percentile(z, q))
              + f"   above z_ceil {100 * (np.arcsinh(m32_ide * s / b) / A >= z_ceil).mean():.3f}%")
    print("\n  (the row whose z-percentiles sit closest to the TRAINING row is the "
          "one that puts m32 sources where the prior expects them; the "
          "'above z_ceil' column is flux the prior would clip away.)")


if __name__ == "__main__":
    main()
