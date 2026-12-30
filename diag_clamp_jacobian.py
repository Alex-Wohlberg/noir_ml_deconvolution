"""
diag_clamp_jacobian.py

Tests the two "cheap fix" hypotheses about the ADMM z-update before any code
is changed:

  (1) sigma_z is matched against the model's timesteps in the WRONG UNITS.
      sigma_z = sqrt(lam/rho) is a noise level in PHYSICAL FLUX (x, z, u all
      live there because A is only linear there), but t_for_sigma compares it
      against sigma(t) = sqrt((1-abar)/abar), which is a noise level in the
      model's NORMALIZED domain. Converting needs the normalization Jacobian
      n'(x) = dy/dx. This script prints n' across the flux range so the size
      of the error is visible, and states the algebraic consequence.

  (2) the [0,1] clamp on the x0 estimate is costing peak flux.
      Reports how often the clamp actually FIRES -- separately at the floor
      and the ceiling, and separately at each position in the reverse chain,
      so "defer it to the last step" can be judged on evidence rather than
      intuition.

Usage:  python diag_clamp_jacobian.py [--iters 30] [--steps 8] [--rho 3.0]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import solver_metrics as SM
from red_pnp_deconvolve import (TorchNorm, load_checkpoint, load_kernel,
                                make_otf, parse_indices)
from admm_diffusion_deconvolve import sigma_of_t, t_for_sigma
from train_conditional_diffusion import cosine_alpha_bar


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default="/home/alex/noir_ml/global/ml-decon/"
                                     "checkpoints_cond_diffusion_npy/best.pt")
    p.add_argument("--data-dir", type=Path,
                   default=Path("/home/alex/noir_ml/global/ml-decon/data/m31bK50"))
    p.add_argument("--indices", default="0:16")
    p.add_argument("--psf-file", default="psf_50_true.fits")
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--rho", type=float, default=3.0)
    p.add_argument("--lam", type=float, default=0.01)
    args = p.parse_args()

    dev = torch.device("cpu")
    model, T, ck = load_checkpoint(args.ckpt, dev)
    ab = cosine_alpha_bar(T)
    sigs = sigma_of_t(ab)
    nrm = ck["dataset_norm"] or json.loads(
        (args.data_dir / "norm.json").read_text())
    onorm, inorm = TorchNorm(nrm["observed"]), TorchNorm(nrm["ideal"])
    has_null = float(ck.get("p_uncond") or 0) > 0

    obs = np.load(args.data_dir / "val_observed.npy")
    ideal = np.load(args.data_dir / "val_ideal.npy")
    idx = parse_indices(args.indices, len(obs))
    y_z = torch.from_numpy(obs[idx]).double()
    b = onorm.inverse(y_z)
    truth = inorm.inverse(torch.from_numpy(ideal[idx]).double())
    truth_np = truth.numpy()[:, 0]
    B, _, H, W = y_z.shape
    K = make_otf(load_kernel(args.psf_file), (H, W), dev)
    K2 = (K.conj() * K).real
    Kb = K.conj() * torch.fft.rfft2(b)

    # ---------- (1) the Jacobian ----------
    pi = nrm["ideal"]
    m, beta = pi["median"], pi["beta"]
    span = pi["hi_s"] - pi["lo_s"]
    nprime = lambda x: 1.0 / (span * np.sqrt(beta ** 2 + (x - m) ** 2))
    ipk = SM.interior_peaks(SM.find_peaks(truth_np), H, W)
    tpk = np.array([truth_np[bb, i, j] for bb, i, j in ipk])

    print("=" * 74)
    print("(1) NORMALIZATION JACOBIAN  n'(x) = dy/dx  [normalized units per flux]")
    print("=" * 74)
    for lab, x in [("background (median)", m),
                   ("median source peak", float(np.median(tpk))),
                   ("95th pct source", float(np.percentile(tpk, 95))),
                   ("brightest source", float(truth_np.max()))]:
        print(f"  {lab:<22} flux {x:10.3f}   n' = {nprime(x):11.5f}")
    print(f"\n  n'(background)/n'(brightest) = {nprime(m)/nprime(truth_np.max()):,.0f}x")
    sz = float(np.sqrt(args.lam / args.rho))
    print(f"\n  sigma_z = sqrt(lam/rho) = {sz:.4f}   -> matched t = "
          f"{t_for_sigma(sigs, sz, 75, 1)}")
    for lab, x in [("background", m), ("median source", float(np.median(tpk)))]:
        s2 = sz * nprime(x)
        print(f"  scaled by n'({lab:<14}) = {s2:.5f} -> t = "
              f"{t_for_sigma(sigs, s2, 75, 1)}   "
              f"(equivalent to lam -> {args.lam*nprime(x)**2:.3e})")
    print("\n  NOTE: sigma_z = sqrt(lam/rho), so multiplying it by a CONSTANT c")
    print("  is algebraically identical to replacing lam with c^2*lam. A fixed")
    print("  reference flux therefore adds NO new degree of freedom -- it only")
    print("  relabels the lambda axis that has already been swept.")

    # ---------- (2) clamp activation ----------
    lo_hits = np.zeros(64); hi_hits = np.zeros(64); n_seen = np.zeros(64)
    z0_max = []

    @torch.no_grad()
    def chain(z, t0, n_steps):
        x_t = ab[int(t0)].sqrt() * z
        grid = np.unique(np.linspace(0, int(t0), max(int(n_steps), 1)).astype(int))[::-1]
        for i, tc in enumerate(grid):
            abt = ab[int(tc)]
            tt = torch.full((z.shape[0],), int(tc), dtype=torch.long)
            eps = model(x_t, y_z, tt)
            z0 = (x_t - (1 - abt).sqrt() * eps) / abt.sqrt()
            lo_hits[i] += float((z0 < 0).float().mean())
            hi_hits[i] += float((z0 > 1).float().mean())
            z0_max.append(float(z0.max()))
            n_seen[i] += 1
            z0 = z0.clamp(0.0, 1.0)
            if i + 1 == len(grid):
                return z0
            abn = ab[int(grid[i + 1])]
            x_t = abn.sqrt() * z0 + (1 - abn).clamp(min=0).sqrt() * eps
        return z0

    x = b.clone(); z = b.clone(); u = torch.zeros_like(b)
    for k in range(args.iters):
        x = torch.fft.irfft2((Kb + args.rho * torch.fft.rfft2(z - u))
                             / (K2 + args.rho), s=(H, W))
        t0 = t_for_sigma(sigs, sz, 75, 1)
        z = inorm.inverse(chain(inorm.forward(x + u), t0, args.steps))
        u = u + x - z

    print("\n" + "=" * 74)
    print(f"(2) CLAMP ACTIVATION  ({args.iters} ADMM iters x {args.steps}-step chain, "
          f"rho={args.rho})")
    print("=" * 74)
    print(f"  truth max        = {truth_np.max():10.3f} flux  -> normalized "
          f"{float(inorm.forward(torch.tensor(truth_np.max()))):.4f}")
    print(f"  largest x0 seen anywhere in any chain step: {max(z0_max):.4f} (normalized)")
    print(f"\n  {'chain step':>11}{'% below 0 (floor)':>20}{'% above 1 (ceiling)':>22}")
    for i in np.where(n_seen > 0)[0]:
        print(f"  {i:>11}{100*lo_hits[i]/n_seen[i]:>19.4f}%"
              f"{100*hi_hits[i]/n_seen[i]:>21.6f}%")
    print(f"\n  TOTAL ceiling activations: {hi_hits.sum():.6f}   "
          f"floor activations: {lo_hits.sum():.3f}")
    if hi_hits.sum() == 0:
        print("\n  => The CEILING NEVER FIRES. Raising it, or deferring it to the")
        print("     last chain step, cannot change the output by even one pixel.")
        print("     The floor is what is active, and the truth genuinely has "
              f"{100*(truth_np<=0).mean():.2f}% of")
        print("     its pixels at zero, so the floor is doing correct work.")


if __name__ == "__main__":
    main()
