#!/usr/bin/env python
"""Go/no-go for timestep loss reweighting (Min-SNR / EDM style).

THE CLAIM UNDER TEST.  The trainer draws t uniformly on [0, T) and weights every
timestep equally.  Min-SNR-gamma and EDM both argue that is wrong because the
timesteps are not equally useful.  For THIS project there is a much sharper
version of the argument available, because we know exactly which timesteps the
solver ever queries: ADMM picks t by matching sigma(t) = sqrt((1-abar)/abar) to
its own denoising level sqrt(lam/rho), with rho annealed geometrically and the
result clamped to [t_min, t_max].

So the decisive question is a bookkeeping one, answerable with no training:

    what FRACTION of the training loss is spent on timesteps the solver
    never visits?

If that fraction is large, uniform weighting is wasting capacity on a regime
that cannot affect the reconstruction, and reweighting has real headroom.  If
it is small, the idea is dead and no GPU time should be spent on it.

This is the same shape of cheap probe as the cos(g, x-truth) test that
correctly predicted a 100-minute sweep from ten forward passes.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import importlib.util
spec = importlib.util.spec_from_file_location(
    "T", "/home/alex/noir_ml/mycode/train_conditional_diffusion.py")
T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)


def t_for_sigma(sigmas, s, t_max, t_min):
    t = int(np.argmin(np.abs(sigmas - s)))
    return max(int(t_min), min(t, int(t_max)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, default=0.01)
    ap.add_argument("--rho", type=float, default=0.1)
    ap.add_argument("--rho-scale", type=float, default=1.05)
    ap.add_argument("--iters", type=int, default=450)
    ap.add_argument("--t-max", type=int, default=188)
    ap.add_argument("--t-min", type=int, default=1)
    ap.add_argument("--steps", type=int, default=4,
                    help="--denoise-steps: the chain below t0 is also visited")
    ap.add_argument("--timesteps", type=int, default=1000)
    args = ap.parse_args()

    ab = T.cosine_alpha_bar(args.timesteps).numpy()
    sigmas = np.sqrt((1.0 - ab) / ab)

    # ---- which t does the solver actually visit? -----------------------
    rho = args.rho
    visits = []
    for k in range(args.iters):
        s = float(np.sqrt(args.lam / rho))
        t0 = t_for_sigma(sigmas, s, args.t_max, args.t_min)
        # tweedie_chain walks a grid from t0 down to ~0 in `steps` steps
        grid = np.unique(np.linspace(t0, 0, args.steps + 1).astype(int))
        visits.extend(int(t) for t in grid if t >= 1)
        rho *= args.rho_scale
    visits = np.array(visits)

    print(f"solver: lam={args.lam} rho={args.rho}*{args.rho_scale}^k "
          f"over {args.iters} iters, t in [{args.t_min},{args.t_max}], "
          f"{args.steps}-step chain")
    print(f"  sigma_z runs {np.sqrt(args.lam/args.rho):.4f} -> "
          f"{np.sqrt(args.lam/(args.rho*args.rho_scale**(args.iters-1))):.3g}")
    print(f"  model calls per band: {len(visits)}")
    print(f"  t visited: min {visits.min()}  median {int(np.median(visits))}  "
          f"max {visits.max()}")

    hi = int(visits.max())
    frac_range = (hi + 1) / args.timesteps
    print(f"\n  the solver NEVER queries t > {hi}.")
    print(f"  that is {100*frac_range:.1f}% of the trained range "
          f"[0,{args.timesteps}).")
    print(f"  uniform-t training therefore spends "
          f"{100*(1-frac_range):.1f}% of its loss on timesteps the solver "
          f"cannot use.")

    # ---- where does the solver concentrate? ----------------------------
    print(f"\n  distribution of the solver's t (what training SHOULD weight):")
    qs = [0, 10, 25, 50, 75, 90, 100]
    for q in qs:
        print(f"    p{q:<3d} {np.percentile(visits, q):8.1f}")
    print(f"\n  {'t range':>12} {'solver calls':>13} {'% of calls':>11} "
          f"{'% of uniform training':>22}")
    edges = [1, 10, 25, 50, 100, 188, 400, 1000]
    for lo, hi_ in zip(edges[:-1], edges[1:]):
        n = int(((visits >= lo) & (visits < hi_)).sum())
        print(f"  {lo:5d}-{hi_:<6d} {n:13d} {100*n/len(visits):10.2f}% "
              f"{100*(hi_-lo)/args.timesteps:21.2f}%")

    # ---- the mismatch ratio --------------------------------------------
    hist = np.bincount(visits, minlength=args.timesteps).astype(float)
    p_solver = hist / hist.sum()
    p_train = np.full(args.timesteps, 1.0 / args.timesteps)
    kl = float(np.sum(p_solver[p_solver > 0]
                      * np.log(p_solver[p_solver > 0]
                               / p_train[p_solver > 0])))
    eff = float(np.exp(-kl))
    print(f"\n  KL(solver || uniform training) = {kl:.3f} nats")
    print(f"  => uniform training is equivalent to using only "
          f"{100*eff:.1f}% of its samples, if only the solver's t mattered.")
    print(f"\n  VERDICT: {'REWEIGHTING HAS HEADROOM' if frac_range < 0.5 else 'little headroom'}"
          f" -- the trained range is {1/frac_range:.1f}x wider than the used one.")


if __name__ == "__main__":
    main()
