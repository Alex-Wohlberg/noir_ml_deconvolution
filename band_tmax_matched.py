#!/usr/bin/env python3
"""Real vs FALSE detections per band -- the column guidance_probe.py is missing.

guidance_probe.py counts local maxima above the truth's threshold and stops
there. That is enough to rank a monotone dial, but it cannot answer the one
question that decides between two checkpoints: when arm A puts down more
sources than arm B, are they REAL? CLAUDE.md 6.2 trap 3 is exactly this --
"never quote completeness without real/false counts", with the cautionary
number that FISTA-L1 bought 67 more real sources with 487 more false ones, and
a GroupNorm checkpoint's "+5.4 pp completeness" was 45 real against 389 false.

So this matches detections to the truth's own detections within 1 px and
reports completeness AND purity side by side.

Same probe geometry as guidance_probe.py -- ONE denoiser call on the ADMM's
first x-update (the rho-ridged Wiener solve), not a 200-iteration solve. The
absolute numbers understate a real run badly (measured: probe 52 sources ->
solver 123 on the same prior). ORDERING between arms is the object here;
absolute values are not.

Both images are detected at the TRUTH's threshold (trap 2) but each
background-subtracts with its OWN sky, which is the other half of that trap.

Usage:
  python band_tmax_matched.py --ckpt A.pt B.pt --labels v1 v2 --t-max 188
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
ap.add_argument("--ckpt", nargs="+", required=True)
ap.add_argument("--labels", nargs="+", default=None)
ap.add_argument("--bands", nargs="+", default=["f435w", "f555w"])
ap.add_argument("--t-max", type=int, nargs="+", default=[100, 188])
ap.add_argument("--n", type=int, default=8)
ap.add_argument("--rho", type=float, default=0.1)
ap.add_argument("--lam", type=float, default=0.01)
ap.add_argument("--steps", type=int, default=4)
ap.add_argument("--guidance", type=float, default=1.0)
ap.add_argument("--match-radius", type=float, default=1.0)
a = ap.parse_args()
labels = a.labels or [c.split("/")[-2] for c in a.ckpt]

dev = torch.device("cpu")
s = 0.008
_t = torch.linspace(0, 1000, 1001, dtype=DT) / 1000
_f = torch.cos((_t + s) / (1 + s) * np.pi / 2) ** 2
ALPHA_BAR = (_f[1:] / _f[0]).clamp(1e-8, 0.9999)
SIGMAS = ((1 - ALPHA_BAR) / ALPHA_BAR).sqrt()
SIGMA_Z = float(np.sqrt(a.lam / a.rho))


def truth_threshold(t, nsig=5.0):
    """the truth's own cut, from its NON-ZERO pixels -- a sigma-clip over the
    whole frame empties out on a 94%-zero catalogue render"""
    f = t[t > 0].ravel()
    for _ in range(5):
        m, sd = np.median(f), f.std()
        keep = np.abs(f - m) < 3 * sd
        if keep.sum() < 16:
            break
        f = f[keep]
    return float(np.median(f) + nsig * f.std())


def detect(img, thr, n=7):
    """3x3 local maxima above thr; flux = n x n box sum, peak, concentration"""
    v, h = img, n // 2
    c = v[1:-1, 1:-1]
    ok = c > thr
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                ok &= c >= v[1 + dy:v.shape[0] - 1 + dy, 1 + dx:v.shape[1] - 1 + dx]
    ys, xs = np.where(ok)
    out = []
    for y, x in zip(ys + 1, xs + 1):
        if h <= y < v.shape[0] - h and h <= x < v.shape[1] - h:
            box = v[y - h:y + h + 1, x - h:x + h + 1]
            out.append((float(y), float(x), float(v[y, x]),
                        float(v[y, x] / box.sum()) if box.sum() > 0 else np.nan))
    return out


def match(rec, tru, r):
    """greedy brightest-first, each truth source consumed once"""
    if not rec or not tru:
        return 0
    ty = np.array([p[0] for p in tru])
    tx = np.array([p[1] for p in tru])
    used = np.zeros(len(tru), bool)
    hit = 0
    for y, x, pk, _ in sorted(rec, key=lambda p: -p[2]):
        d = np.hypot(ty - y, tx - x)
        d[used] = np.inf
        j = int(np.argmin(d))
        if d[j] <= r:
            used[j] = True
            hit += 1
    return hit


print()
print("=" * 96)
print(f"REAL vs FALSE, per band -- {a.n} patches, {a.steps}-step chain, w={a.guidance}, "
      f"match {a.match_radius} px")
print(f"  sigma_z {SIGMA_Z:.4f} -> natural t {int(torch.argmin((SIGMAS - SIGMA_Z).abs()))}; "
      f"t_max above that does not bind")
print("=" * 96)
print(f"  {'ckpt':<12s} {'band':<6s} {'t':>4s} {'n_true':>7s} {'n_det':>6s} {'real':>6s} "
      f"{'false':>6s} {'compl':>7s} {'purity':>7s} {'conc':>7s} {'flux':>7s}")

for band in a.bands:
    dd = f"{ML}/data/m32_sim_{band}_p128_common"
    dn = json.load(open(f"{dd}/norm.json"))
    st_o, st_i = TorchNorm(dn["observed"]), TorchNorm(dn["ideal"])
    zo = torch.from_numpy(np.load(f"{dd}/val_observed.npy")[:a.n]).to(DT)
    zi = torch.from_numpy(np.load(f"{dd}/val_ideal.npy")[:a.n]).to(DT)
    b = st_o.inverse(zo)
    truth = st_i.inverse(zi)
    tnp = truth.numpy()[:, 0]
    THR = [truth_threshold(t) for t in tnp]
    TRU = [detect(t, th) for t, th in zip(tnp, THR)]
    n_true = sum(len(t) for t in TRU)
    conc_true = np.nanmedian([p[3] for t in TRU for p in t])

    psf = np.asarray(fits.getdata(f"psf_m32sim_{band}.fits"), float)
    K = make_otf(psf, b.shape[-2:], dev)
    sky = float(np.median(b.numpy()))
    B_ = torch.fft.rfft2(b - sky)
    x0 = torch.fft.irfft2(K.conj() * B_ / (K.abs() ** 2 + a.rho), b.shape[-2:]) + sky

    print(f"  {'TRUTH':<12s} {band:<6s} {'-':>4s} {n_true:7d} {n_true:6d} {n_true:6d} "
          f"{0:6d} {1.0:7.2f} {1.0:7.2f} {conc_true:7.3f} {1.0:7.3f}")

    for ck_path, lab in zip(a.ckpt, labels):
        model, T, ck = load_checkpoint(ck_path, dev, weights="ema", dtype=torch.float32)
        ck_norm = ck["dataset_norm"]
        _l = ck.get("dataset_norms")
        if _l and len(_l) > 1:                  # multi-band: pick THIS band's entry
            w = dn["observed"]["median"]
            hit = next((n for n in _l
                        if abs(n["observed"]["median"] - w) < 1e-4 * max(1.0, abs(w))), None)
            if hit is None:
                raise SystemExit(f"{lab}: no norm entry matches {band}'s median {w}")
            ck_norm = hit
        ck_o, ck_i = TorchNorm(ck_norm["observed"]), TorchNorm(ck_norm["ideal"])
        y_z = ck_o.forward(b)
        for tm in a.t_max:
            t0 = int(torch.argmin((SIGMAS - SIGMA_Z).abs()).clamp(1, tm))
            with torch.no_grad():
                z0 = tweedie_chain(model, ck_i.forward(x0), y_z, t0, a.steps, ALPHA_BAR,
                                   guidance=a.guidance, has_null=True, eta=0.0,
                                   generator=torch.Generator().manual_seed(0),
                                   clamp=(0.0, 1.0), renoise=True)
            rec = ck_i.inverse(z0).numpy()[:, 0]
            nd = nr = 0
            cc = []
            for r_, th, tt in zip(rec, THR, TRU):
                d = detect(r_, th)
                nd += len(d)
                nr += match(d, tt, a.match_radius)
                cc += [p[3] for p in d]
            print(f"  {lab:<12s} {band:<6s} {t0:4d} {n_true:7d} {nd:6d} {nr:6d} "
                  f"{nd - nr:6d} {nr / max(n_true, 1):7.2f} {nr / max(nd, 1):7.2f} "
                  f"{np.nanmedian(cc):7.3f} {rec.sum() / tnp.sum():7.3f}")
    print()
