#!/usr/bin/env python3
"""Is classifier-free guidance a working source-count dial on these checkpoints?

The go/no-go before spending hours on a solver sweep -- the same move as the
cos(x-D(x), x-truth) probe in CLAUDE.md 4.4, where ten forward passes correctly
called a 100-minute run.

Both m32sim checkpoints were trained with p_uncond = 0.15, so they carry a
trained null token and `--guidance` in admm_diffusion_deconvolve.py already does

    eps = (1-w) * eps(x_t, null, t)  +  w * eps(x_t, y, t)

The unconditional branch of these priors is the flux-DRAINING, non-sharpening
operator measured in noir-ml-conditioning-is-what-works (concentration 0.019).
So w > 1 extrapolates AWAY from draining -> more/sharper sources, and w < 1
blends toward it -> fewer. That predicts the sign of the dial; this measures
whether it has any usable RANGE.

Not a solver run: the denoiser is probed on the iterate the ADMM's first
x-update actually produces (the rho-ridged Wiener solve of b), which is where
the chain does most of its committing. Absolute numbers will not match a
200-iteration run -- the TREND IN w is the object of the experiment.
"""
import argparse
import json

import numpy as np
import torch
from astropy.io import fits

from model_denoise import load_checkpoint, tweedie_chain
from red_pnp_deconvolve import TorchNorm, make_otf

ML = "/home/alex/noir_ml/global/ml-decon"
DT = torch.float64

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default=f"{ML}/m32sim_arms/ckpt_m32sim_f435w_wide/best.pt")
ap.add_argument("--data-dir", default=f"{ML}/data/m32_sim_f435w_p128")
ap.add_argument("--psf-file", default="psf_m32sim_f435w.fits")
ap.add_argument("--n", type=int, default=4)
ap.add_argument("--rho", type=float, default=0.1)
ap.add_argument("--lam", type=float, default=0.01)
ap.add_argument("--steps", type=int, default=4)
ap.add_argument("--t-max", type=int, default=75)
ap.add_argument("--guidance", type=float, nargs="+",
                default=[0.4, 0.7, 1.0, 1.3, 1.6, 2.0])
ap.add_argument("--label", default="")
a = ap.parse_args()

dev = torch.device("cpu")
model, T, ck = load_checkpoint(a.ckpt, dev, weights="ema", dtype=torch.float32)
if not (float(ck.get("p_uncond") or 0.0) > 0):
    raise SystemExit("checkpoint has no trained null token; guidance is undefined")

# ---- schedules, as the solver builds them ----------------------------------
betas = torch.linspace(1e-4, 0.02, T, dtype=DT) if ck["diffusion"].get("schedule") \
    == "linear" else None
if betas is None:                                  # cosine, the trained default
    s = 0.008
    t = torch.linspace(0, T, T + 1, dtype=DT) / T
    f = torch.cos((t + s) / (1 + s) * np.pi / 2) ** 2
    alpha_bar = (f[1:] / f[0]).clamp(1e-8, 0.9999)
else:
    alpha_bar = torch.cumprod(1 - betas, 0)
sigmas = ((1 - alpha_bar) / alpha_bar).sqrt()

# ---- data, in flux, with the split-norms handling --------------------------
dn = json.load(open(f"{a.data_dir}/norm.json"))
store_o, store_i = TorchNorm(dn["observed"]), TorchNorm(dn["ideal"])
ck_norm = ck["dataset_norm"]
# MULTI-BAND CHECKPOINT: "dataset_norm" is only the FIRST --data-dir's. The
# entries differ in observed.median (the per-band sky), so probing F555W with
# F435W's 207.17 instead of 385.66 misplaces the conditioning by 178 counts --
# 2.6 beta, well past the asinh knee. Same selection rule the solver uses.
_l = ck.get("dataset_norms")
if _l and len(_l) > 1:
    _w = dn["observed"]["median"]
    _hit = next((n for n in _l if abs(n["observed"]["median"] - _w) < 1e-4 * max(1.0, abs(_w))), None)
    if _hit is None:
        raise SystemExit(f"multi-band checkpoint has medians "
                         f"{[n['observed']['median'] for n in _l]} but this data dir's is "
                         f"{_w} -- no match, refusing to probe against the wrong band")
    ck_norm = _hit
    print(f"[norm] multi-band checkpoint: matched observed median {_w:.2f}")
ck_o, ck_i = TorchNorm(ck_norm["observed"]), TorchNorm(ck_norm["ideal"])

zo = torch.from_numpy(np.load(f"{a.data_dir}/val_observed.npy")[:a.n]).to(DT)
zi = torch.from_numpy(np.load(f"{a.data_dir}/val_ideal.npy")[:a.n]).to(DT)
b = store_o.inverse(zo)                      # measurement, physical flux
truth = store_i.inverse(zi)
y_z = ck_o.forward(b)                        # conditioning, CHECKPOINT domain

psf = np.asarray(fits.getdata(a.psf_file), float)
K = make_otf(psf, b.shape[-2:], dev)

# ---- the ADMM's first x-update: the rho-ridged Fourier solve ---------------
# x = F^-1[ conj(K) B / (|K|^2 + rho) ] -- exact, and the ridge is what keeps
# the suppressed modes damped instead of amplified (CLAUDE.md 5.1).
sky = float(np.median(b.numpy()))
B_ = torch.fft.rfft2(b - sky)
x0 = torch.fft.irfft2(K.conj() * B_ / (K.abs() ** 2 + a.rho), b.shape[-2:]) + sky

sigma_z = float(np.sqrt(a.lam / a.rho))


def truth_threshold(t, nsig=5.0):
    """every arm detected at the TRUTH's cut (CLAUDE.md 6.2 trap 2); the scale
    comes from the NON-ZERO truth pixels because the clip empties out on a
    94%-zero field"""
    f = t[t > 0].ravel()
    for _ in range(5):
        m, s = np.median(f), f.std()
        keep = np.abs(f - m) < 3 * s
        if keep.sum() < 16:
            break
        f = f[keep]
    return float(np.median(f) + nsig * f.std())


def score(img, thr, n=7):
    v, h = img, n // 2
    c = v[1:-1, 1:-1]
    ok = c > thr
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                ok &= c >= v[1 + dy:v.shape[0] - 1 + dy, 1 + dx:v.shape[1] - 1 + dx]
    ys, xs = np.where(ok)
    cc = []
    for y, x in zip(ys + 1, xs + 1):
        if h <= y < v.shape[0] - h and h <= x < v.shape[1] - h:
            box = v[y - h:y + h + 1, x - h:x + h + 1]
            if box.sum() > 0:
                cc.append(v[y, x] / box.sum())
    return len(ys), (float(np.median(cc)) if cc else np.nan)


tnp = truth.numpy()[:, 0]
THR = [truth_threshold(t) for t in tnp]
tn = [score(t, th) for t, th in zip(tnp, THR)]

name = a.label or a.ckpt.split("/")[-2]
print()
print("=" * 72)
print(f"GUIDANCE AS A COMMITMENT DIAL -- {name}")
print(f"  data {a.data_dir.split('/')[-1]}   sigma_z {sigma_z:.4f} -> t<= {a.t_max}"
      f"   {a.steps}-step chain   {a.n} patches")
print("=" * 72)
print(f"  {'w':>5s} {'sources/patch':>14s} {'vs truth':>9s} {'conc':>8s} {'flux/truth':>11s}")
print(f"  {'TRUTH':>5s} {np.mean([s for s, _ in tn]):14.1f} {1.0:9.2f} "
      f"{np.median([c for _, c in tn]):8.3f} {1.0:11.3f}")

for w in a.guidance:
    with torch.no_grad():
        z0 = tweedie_chain(model, ck_i.forward(x0), y_z,
                           int(torch.argmin((sigmas - sigma_z).abs()).clamp(1, a.t_max)),
                           a.steps, alpha_bar, guidance=w, has_null=True, eta=0.0,
                           generator=torch.Generator().manual_seed(0),
                           clamp=(0.0, 1.0), renoise=True)
    rec = ck_i.inverse(z0).numpy()[:, 0]
    sc = [score(r, th) for r, th in zip(rec, THR)]
    ns = np.mean([s for s, _ in sc])
    print(f"  {w:5.2f} {ns:14.1f} {ns / np.mean([s for s, _ in tn]):9.2f} "
          f"{np.median([c for _, c in sc]):8.3f} {rec.sum() / tnp.sum():11.3f}")
