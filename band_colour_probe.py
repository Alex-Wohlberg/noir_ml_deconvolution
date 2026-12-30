#!/usr/bin/env python3
"""Per-source B-V error -- the one measurement that tests why we train jointly.

Every probe so far reports a SUMMED flux ratio per band, and the ratio of those
two numbers is a MEAN colour offset. But the argument for one prior over both
filters is about SCATTER, not the mean: whatever bias the prior carries is
common-mode across the bands and cancels out of B-V, whereas two separately-
trained priors carry two different biases whose difference lands on the colour
axis as scatter. A mean offset is a zero point and is calibratable; scatter is
not. So a summed-flux ratio cannot confirm or refute the design (and
noir-ml-admm-floor-sparse-tau already records summed ratios hiding per-source
photometry once before).

This measures it directly. The two _common datasets share a patch grid --
identical index, corner_y, corner_x and split in both manifests -- so val patch
i is the same sky in both filters, and sources can be matched ACROSS bands.

    truth:  detect in B, detect in V, match within 1 px  -> true B-V
    recon:  same, per arm                                -> recon B-V
    match recon pairs back to truth pairs                -> per-source delta

Reported as median (the clump offset) and 1.4826*MAD, the convention
cmd_forced.py uses, so the numbers sit next to the recorded full-frame values
(matched arm clump -0.010 / MAD 0.542; shared arm -0.134 / 0.462).

TRAP 4 IS LOAD-BEARING HERE. Colour is measured over matched detections only,
so an arm that detects fewer, brighter sources is scored on an easier
population. The per-arm block below is therefore NOT a fair ranking on its own;
the COMMON-SUBSET block, restricted to truth sources every arm found, is.
Read that one.

Detection uses the TRUTH's threshold for every image (trap 2) while each image
background-subtracts with its OWN sky (the other half of trap 2).

Usage:
  python band_colour_probe.py --arm joint=A.pt,A.pt --arm matched=B.pt,V.pt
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
ap.add_argument("--arm", action="append", required=True,
                help="NAME=ckpt_f435w,ckpt_f555w (same path twice = one shared prior)")
ap.add_argument("--n", type=int, default=8)
ap.add_argument("--rho", type=float, default=0.1)
ap.add_argument("--lam", type=float, default=0.01)
ap.add_argument("--steps", type=int, default=4)
ap.add_argument("--t-max", type=int, default=188)
ap.add_argument("--guidance", type=float, default=1.0)
ap.add_argument("--match-radius", type=float, default=1.0)
a = ap.parse_args()

BANDS = ("f435w", "f555w")
s = 0.008
_t = torch.linspace(0, 1000, 1001, dtype=DT) / 1000
_f = torch.cos((_t + s) / (1 + s) * np.pi / 2) ** 2
ALPHA_BAR = (_f[1:] / _f[0]).clamp(1e-8, 0.9999)
SIGMAS = ((1 - ALPHA_BAR) / ALPHA_BAR).sqrt()
T0 = int(torch.argmin((SIGMAS - float(np.sqrt(a.lam / a.rho))).abs()).clamp(1, a.t_max))
dev = torch.device("cpu")


def clipped_sky(img):
    f = img.ravel()
    for _ in range(5):
        m, sd = np.median(f), f.std()
        keep = np.abs(f - m) < 3 * sd
        if keep.sum() < 64:
            break
        f = f[keep]
    return float(np.median(f))


def truth_threshold(t, nsig=5.0):
    f = t[t > 0].ravel()
    for _ in range(5):
        m, sd = np.median(f), f.std()
        keep = np.abs(f - m) < 3 * sd
        if keep.sum() < 16:
            break
        f = f[keep]
    return float(np.median(f) + nsig * f.std())


def detect(img, thr):
    """3x3 local maxima above thr; flux = 3x3 box sum minus this image's own sky"""
    sky = clipped_sky(img)
    v = img
    c = v[1:-1, 1:-1]
    ok = c > thr
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                ok &= c >= v[1 + dy:v.shape[0] - 1 + dy, 1 + dx:v.shape[1] - 1 + dx]
    ys, xs = np.where(ok)
    out = []
    for y, x in zip(ys + 1, xs + 1):
        if 1 <= y < v.shape[0] - 1 and 1 <= x < v.shape[1] - 1:
            fl = float(v[y - 1:y + 2, x - 1:x + 2].sum() - 9 * sky)
            if fl > 0:
                out.append((float(y), float(x), fl))
    return out


def pair(bb, vv, r):
    """match B to V by position; returns (y, x, colour) with colour = -2.5log10(Fb/Fv)"""
    if not bb or not vv:
        return []
    vy = np.array([p[0] for p in vv])
    vx = np.array([p[1] for p in vv])
    used = np.zeros(len(vv), bool)
    out = []
    for y, x, fb in sorted(bb, key=lambda p: -p[2]):
        d = np.hypot(vy - y, vx - x)
        d[used] = np.inf
        j = int(np.argmin(d))
        if d[j] <= r:
            used[j] = True
            out.append((y, x, -2.5 * np.log10(fb / vv[j][2])))
    return out


def to_truth(rec_pairs, tru_pairs, r):
    """key each recon pair to the truth pair it sits on -> {truth_idx: delta}"""
    if not rec_pairs or not tru_pairs:
        return {}
    ty = np.array([p[0] for p in tru_pairs])
    tx = np.array([p[1] for p in tru_pairs])
    used = np.zeros(len(tru_pairs), bool)
    out = {}
    for y, x, col in rec_pairs:
        d = np.hypot(ty - y, tx - x)
        d[used] = np.inf
        j = int(np.argmin(d))
        if d[j] <= r:
            used[j] = True
            out[j] = col - tru_pairs[j][2]
    return out


# ---- data, truth catalogue, and the Wiener iterate, once ---------------------
DATA, TRUTH_PAIRS = {}, []
for band in BANDS:
    dd = f"{ML}/data/m32_sim_{band}_p128_common"
    dn = json.load(open(f"{dd}/norm.json"))
    st_o, st_i = TorchNorm(dn["observed"]), TorchNorm(dn["ideal"])
    b = st_o.inverse(torch.from_numpy(np.load(f"{dd}/val_observed.npy")[:a.n]).to(DT))
    truth = st_i.inverse(torch.from_numpy(np.load(f"{dd}/val_ideal.npy")[:a.n]).to(DT))
    psf = np.asarray(fits.getdata(f"psf_m32sim_{band}.fits"), float)
    K = make_otf(psf, b.shape[-2:], dev)
    sky = float(np.median(b.numpy()))
    B_ = torch.fft.rfft2(b - sky)
    x0 = torch.fft.irfft2(K.conj() * B_ / (K.abs() ** 2 + a.rho), b.shape[-2:]) + sky
    tnp = truth.numpy()[:, 0]
    DATA[band] = dict(dn=dn, b=b, x0=x0, tnp=tnp,
                      thr=[truth_threshold(t) for t in tnp])

for i in range(a.n):
    TRUTH_PAIRS.append(pair(detect(DATA["f435w"]["tnp"][i], DATA["f435w"]["thr"][i]),
                            detect(DATA["f555w"]["tnp"][i], DATA["f555w"]["thr"][i]),
                            a.match_radius))
n_truth_pairs = sum(len(p) for p in TRUTH_PAIRS)
tcol = np.array([p[2] for pp in TRUTH_PAIRS for p in pp])

print()
print("=" * 88)
print(f"PER-SOURCE B-V ERROR -- {a.n} patches, t={T0}, {a.steps}-step chain, w={a.guidance}")
print(f"  truth has {n_truth_pairs} sources detected in BOTH bands; "
      f"true colour median {np.median(tcol):+.3f}  spread {1.4826*np.median(np.abs(tcol-np.median(tcol))):.3f}")
print("=" * 88)

RES = {}
for spec in a.arm:
    name, cks = spec.split("=", 1)
    ck_b, ck_v = cks.split(",")
    rec_det = {}
    for band, ck_path in zip(BANDS, (ck_b, ck_v)):
        model, T, ck = load_checkpoint(ck_path, dev, weights="ema", dtype=torch.float32)
        ck_norm = ck["dataset_norm"]
        _l = ck.get("dataset_norms")
        if _l and len(_l) > 1:
            w = DATA[band]["dn"]["observed"]["median"]
            hit = next((n for n in _l if abs(n["observed"]["median"] - w)
                        < 1e-4 * max(1.0, abs(w))), None)
            if hit is None:
                raise SystemExit(f"{name}/{band}: no norm entry matches median {w}")
            ck_norm = hit
        ck_o, ck_i = TorchNorm(ck_norm["observed"]), TorchNorm(ck_norm["ideal"])
        with torch.no_grad():
            z0 = tweedie_chain(model, ck_i.forward(DATA[band]["x0"]),
                               ck_o.forward(DATA[band]["b"]), T0, a.steps, ALPHA_BAR,
                               guidance=a.guidance, has_null=True, eta=0.0,
                               generator=torch.Generator().manual_seed(0),
                               clamp=(0.0, 1.0), renoise=True)
        rec = ck_i.inverse(z0).numpy()[:, 0]
        rec_det[band] = [detect(r, th) for r, th in zip(rec, DATA[band]["thr"])]
    deltas = {}
    for i in range(a.n):
        p = pair(rec_det["f435w"][i], rec_det["f555w"][i], a.match_radius)
        for j, d in to_truth(p, TRUTH_PAIRS[i], a.match_radius).items():
            deltas[(i, j)] = d
    RES[name] = deltas

hdr = f"  {'arm':<10s} {'pairs':>6s} {'of truth':>9s} {'clump dB-V':>11s} {'MAD':>7s}"
print("\n  --- each arm on ITS OWN detections (selection-coupled -- see trap 4) ---")
print(hdr)
for name, d in RES.items():
    v = np.array(list(d.values()))
    print(f"  {name:<10s} {len(v):6d} {len(v)/max(n_truth_pairs,1):9.2f} "
          f"{np.median(v):+11.3f} {1.4826*np.median(np.abs(v-np.median(v))):7.3f}")

common = set.intersection(*(set(d) for d in RES.values())) if RES else set()
print(f"\n  --- COMMON SUBSET: the {len(common)} sources EVERY arm found (the fair one) ---")
print(hdr)
for name, d in RES.items():
    v = np.array([d[k] for k in sorted(common)])
    if v.size == 0:
        continue
    print(f"  {name:<10s} {len(v):6d} {len(v)/max(n_truth_pairs,1):9.2f} "
          f"{np.median(v):+11.3f} {1.4826*np.median(np.abs(v-np.median(v))):7.3f}")
print()
