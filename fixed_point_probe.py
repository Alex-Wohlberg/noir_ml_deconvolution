#!/usr/bin/env python3
"""||D(x) - x|| on TRUE patches: is the denoiser a fixed point on the sharp manifold?

This is the quantity `--identity-frac` exists to control, and the one that decides
whether `--identity-t-max` can be raised. The identity rows are trained with ZERO
noise -- x_t = sqrt(abar_t) * sharp with target eps = 0 -- so the test has to
reproduce that exactly: feed the true sharp patch, scale it to timestep t, take
one Tweedie step, and see how far it moved. renoise=False does precisely that
scaling (model_denoise.py: `x_t = alpha_bar[t0].sqrt() * z`), so no noise is
injected and any movement is the network's own bias.

Why it matters: past identity_t_max the fixed-point term was never trained, and
the operator is documented to degrade hard there (0.015 at t=50, 0.216 at t=100,
46.6 at t=200 on an identity_t_max=100 checkpoint). That is why t_max cannot
simply be raised at inference, and it is the risk of raising T_ID at training
time -- the identity rows spread over a wider range, thinning per-timestep.

Run this BEFORE and AFTER a T_ID change. If the residual at t=50/100 got worse,
raise --identity-frac rather than putting T_ID back.

Usage:
  python fixed_point_probe.py --ckpt <best.pt> --data-dir <...>_common [--t 5 20 50 100 150 200]
"""
import argparse
import json

import numpy as np
import torch

from model_denoise import load_checkpoint, tweedie_chain
from red_pnp_deconvolve import TorchNorm

ML = "/home/alex/noir_ml/global/ml-decon"
DT = torch.float64

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--data-dir", default=f"{ML}/data/m32_sim_f435w_p128_common")
ap.add_argument("--t", type=int, nargs="+", default=[5, 20, 50, 100, 150, 200])
ap.add_argument("--n", type=int, default=8, help="val patches")
ap.add_argument("--label", default="")
a = ap.parse_args()

dev = torch.device("cpu")
model, T, ck = load_checkpoint(a.ckpt, dev, weights="ema", dtype=torch.float32)

s = 0.008
tt = torch.linspace(0, T, T + 1, dtype=DT) / T
f = torch.cos((tt + s) / (1 + s) * np.pi / 2) ** 2
alpha_bar = (f[1:] / f[0]).clamp(1e-8, 0.9999)

dn = json.load(open(f"{a.data_dir}/norm.json"))
ck_norm = ck["dataset_norm"]
_l = ck.get("dataset_norms")
if _l and len(_l) > 1:                      # multi-band: pick THIS band's entry
    w = dn["observed"]["median"]
    hit = next((n for n in _l if abs(n["observed"]["median"] - w) < 1e-4 * max(1.0, abs(w))), None)
    if hit is None:
        raise SystemExit(f"no norm entry matches this data dir's median {w}")
    ck_norm = hit
ck_o, ck_i = TorchNorm(ck_norm["observed"]), TorchNorm(ck_norm["ideal"])
st_o, st_i = TorchNorm(dn["observed"]), TorchNorm(dn["ideal"])

zo = torch.from_numpy(np.load(f"{a.data_dir}/val_observed.npy")[:a.n]).to(DT)
zi = torch.from_numpy(np.load(f"{a.data_dir}/val_ideal.npy")[:a.n]).to(DT)
truth_flux = st_i.inverse(zi)
y_z = ck_o.forward(st_o.inverse(zo))        # conditioning, checkpoint domain
z = ck_i.forward(truth_flux)                # the TRUE sharp patch, in net domain


# NO concentration column here, deliberately. Peak-finding on a 94.5%-zero field
# needs the truth's detection threshold (CLAUDE.md 6.2 trap 2); an unthresholded
# `c > 0` criterion picks up every nonzero pixel that happens to be a local max
# and reports ~0.00x regardless of what the denoiser did. Use
# cmp_prior_patches.py for concentration. This probe answers one question --
# does D move a true patch -- and the residual and flux columns answer it.

name = a.label or "/".join(a.ckpt.split("/")[-2:])
print()
print("=" * 74)
print(f"FIXED-POINT RESIDUAL  ||D(x)-x||/||x||  on TRUE patches -- {name}")
print(f"  data {a.data_dir.split('/')[-1]}   {a.n} patches   1 Tweedie step, NO noise")
print(f"  checkpoint trained with identity_t_max={ck.get('identity_t_max')}  "
      f"identity_frac={ck.get('identity_frac')}")
print("=" * 74)
print(f"  {'t':>5s} {'||D(x)-x||/||x|| (z)':>21s} {'flux ratio':>11s}")
for t in a.t:
    with torch.no_grad():
        z0 = tweedie_chain(model, z, y_z, int(t), 1, alpha_bar, guidance=1.0,
                           has_null=False, eta=0.0, clamp=(0.0, 1.0),
                           renoise=False)
    rel = float((z0 - z).norm() / z.norm())
    out_flux = ck_i.inverse(z0)
    fr = float(out_flux.sum() / truth_flux.sum())
    print(f"  {t:5d} {rel:21.4f} {fr:11.3f}")
print("\n  reference (CLAUDE.md 4.x): a checkpoint trained WITH the identity term")
print("  reads 0.003 / 0.023 / 0.120 at t=5/20/50; one trained WITHOUT it reads")
print("  0.109 / 0.190 / 0.400 and drains flux to 0.917 / 0.857 / 0.678.")
