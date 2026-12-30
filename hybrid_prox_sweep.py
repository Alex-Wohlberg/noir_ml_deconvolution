"""
hybrid_prox_sweep.py

Replace the hard "diffusion prox for the first half, L1 for the rest" cutoff
in deconv_diffusion_pnp.py with a SMOOTH handover, and sweep the options.

Three blending schemes (--mode), all driven by a ramp w(it) in [0, 1] that
goes 0 -> 1 over the run (w = 0 is pure diffusion prior, w = 1 is pure L1):

  linear   convex combination of the two prox outputs:
               out = (1 - w) * diffusion_prox(v) + w * L1_prox(v)
           Both operators see the same input; their results are mixed.

  strength composition with ramped strengths ("pure strength"): the
           diffusion prox runs at its annealed temperature, then the L1
           soft-threshold is applied to ITS OUTPUT with a threshold that
           ramps up from 0:
               out = L1_prox(diffusion_prox(v), thresh * w)
           This is the "both always on, strengths crossfade" reading.

  spaced   the prior appears periodically, and the period GROWS (every
           `p0` iterations early, stretching geometrically to `p1` late):
               out = diffusion_prox(v)   if it % period(it) == 0
                     L1_prox(v)          otherwise

Evaluation: photometry completeness/spurious against the sharp truth via
photometry_compare.detect/match (the metric the tuning targets).

Usage:
  python hybrid_prox_sweep.py --mode linear --maxiter 300
  python hybrid_prox_sweep.py --sweep          # run the built-in grid
"""

import argparse
import itertools
import os

import numpy as np
import torch

import jax
jax.config.update("jax_disable_jit", True)   # prox bridges to torch; see
                                             # deconv_diffusion_pnp.py

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm

import scico.numpy as snp
from scico import functional, linop, loss
from scico.optimize import PGM, AcceleratedPGM
from scico.optimize.pgm import LineSearchStepSize

from astropy.io import fits

from denoise_probe import DiffusionDenoiser, concentration
from photometry_compare import detect, match


# ----------------------------------------------------------------------------
# Hybrid prox: diffusion prior <-> L1, blended over the iterations
# ----------------------------------------------------------------------------
class HybridProx(functional.Functional):
    has_eval = False
    has_prox = True

    def __init__(self, denoiser: DiffusionDenoiser, sigmas: np.ndarray,
                 maxiter: int, mode: str = "linear",
                 l1_thresh: float = 3.5e-7, ramp_power: float = 1.0,
                 w_start: float = 0.0, w_end: float = 1.0,
                 period0: int = 10, period1: int = 50,
                 nonneg: bool = True, prox_steps: int = 1,
                 reweight_period: int = 50, reweight_eps: float = None,
                 reweight_start: int = 100):
        super().__init__()
        self.d = denoiser
        self.sigmas = np.asarray(sigmas, dtype=np.float64)
        self.maxiter = int(maxiter)
        self.mode = mode
        self.l1 = functional.L1Norm()
        self.l1_thresh = float(l1_thresh)
        self.ramp_power = float(ramp_power)
        self.w_start, self.w_end = float(w_start), float(w_end)
        self.period0, self.period1 = int(period0), int(period1)
        self.nonneg = nonneg
        self.prox_steps = int(prox_steps)
        self.solver = None
        self._i = 0
        self.calls = 0
        self.n_prior = 0          # how many iterations actually used the prior

        # -- reweighted L1 (Candes, Wakin & Boyd 2008) state ------------------
        # w_i = 1 / (|x_i| + eps): pixels that survived the last round with
        # large amplitude get a SMALLER effective threshold next round (less
        # shrinkage), while near-zero pixels get a LARGER threshold (more
        # aggressively zeroed). This counteracts LASSO's uniform amplitude
        # bias -- the mechanism measured to suppress faint neighbours of
        # bright sources (3-9px halo, recon/truth ~0.43-0.69x).
        self.reweight_period = int(reweight_period)
        self.reweight_start = int(reweight_start)
        # eps sets the max per-pixel weight (1/eps); default ties it to the
        # base threshold so early rounds (uniform weights) match plain L1.
        self.reweight_eps = (float(reweight_eps) if reweight_eps is not None
                             else self.l1_thresh)
        self._weights = None      # per-pixel threshold multiplier, lazily init

    # -- schedules ------------------------------------------------------------
    def weight(self, it):
        """Handover ramp: 0 (all prior) -> 1 (all L1)."""
        frac = min(max(it / max(self.maxiter - 1, 1), 0.0), 1.0)
        return self.w_start + (self.w_end - self.w_start) * frac ** self.ramp_power

    def period(self, it):
        """Prior cadence for --mode spaced: grows period0 -> period1."""
        frac = min(max(it / max(self.maxiter - 1, 1), 0.0), 1.0)
        return max(1, int(round(self.period0 *
                                (self.period1 / self.period0) ** frac)))

    def _diffuse(self, v_np, sig):
        t_max = max(int(self.d.t_from_sigma(sig)), 1)
        return self.d.denoise(v_np, t=t_max, steps=self.prox_steps)

    def _l1(self, v_np, thresh):
        x = snp.clip(snp.array(v_np), 0, None) if self.nonneg else snp.array(v_np)
        return np.asarray(self.l1.prox(x, lam=float(thresh)), dtype=np.float32)

    def _reweighted_l1(self, v_np, thresh, it):
        """Reweighted L1: per-pixel threshold thresh * w_i, w_i = eps/(|x|+eps).

        w_i in (0, 1]: w_i -> 1 for x_i near 0 (full shrinkage, prunes
        background), w_i -> eps/|x_i| -> 0 for large |x_i| (almost no
        shrinkage, so bright/established pixels stop losing amplitude each
        round). Weights come from the PREVIOUS round's solution, refreshed
        every reweight_period iterations (updating every iteration is both
        wasteful and unstable -- the weights need a settled estimate).
        """
        if self._weights is None or it < self.reweight_start:
            w = np.ones_like(v_np)                    # round 0 == plain L1
        else:
            w = self.reweight_eps / (np.abs(self._weights) + self.reweight_eps)
        x = np.clip(v_np, 0, None) if self.nonneg else v_np
        out = np.asarray(
            self.l1.prox(snp.array(x), lam=snp.array(thresh * w)),
            dtype=np.float32)
        if (it >= self.reweight_start
                and (it - self.reweight_start) % self.reweight_period == 0):
            self._weights = out.copy()                 # refresh for next round
        elif self._weights is None:
            self._weights = out.copy()
        return out

    # -- the prox -------------------------------------------------------------
    def prox(self, v, lam=1.0, **kwargs):
        it = getattr(self.solver, "itnum", None)
        if it is None:
            it = self._i
        it = int(it)
        sig = float(self.sigmas[min(it, len(self.sigmas) - 1)])
        self._i += 1
        self.calls += 1
        v_np = np.asarray(v, dtype=np.float32)
        w = self.weight(it)

        if self.mode == "linear":
            d_out = self._diffuse(v_np, sig)
            l_out = self._l1(v_np, self.l1_thresh)
            out = (1.0 - w) * d_out + w * l_out
            self.n_prior += 1

        elif self.mode == "strength":
            # both always on; the L1 threshold ramps up while the diffusion
            # temperature (sig) is already annealing down
            d_out = self._diffuse(v_np, sig)
            out = self._l1(d_out, self.l1_thresh * w)
            self.n_prior += 1

        elif self.mode == "spaced":
            if it % self.period(it) == 0:
                out = self._diffuse(v_np, sig)
                self.n_prior += 1
            else:
                out = self._l1(v_np, self.l1_thresh)

        elif self.mode == "l1only":          # control
            out = self._l1(v_np, self.l1_thresh)

        elif self.mode == "prioronly":       # control
            out = self._diffuse(v_np, sig)
            self.n_prior += 1

        elif self.mode == "reweighted":
            out = self._reweighted_l1(v_np, self.l1_thresh, it)

        elif self.mode == "reweighted_spaced":
            # reweighted L1 as the base regularizer, with the diffusion prior
            # still spliced in periodically (grown cadence, as in "spaced")
            if it % self.period(it) == 0:
                out = self._diffuse(v_np, sig)
                self.n_prior += 1
                if self._weights is None:
                    self._weights = out.copy()
            else:
                out = self._reweighted_l1(v_np, self.l1_thresh, it)

        else:
            raise ValueError(f"unknown mode {self.mode}")

        if self.nonneg:
            out = np.clip(out, 0, None)
        return snp.array(np.asarray(out, dtype=np.float32))


# ----------------------------------------------------------------------------
# Problem setup + run
# ----------------------------------------------------------------------------
def build_sigmas(d, maxiter, t_start, t_end):
    ab = d.schedule.alpha_bars
    def flux_for_t(tt):
        tt = int(np.clip(tt, 0, d.T - 1))
        s = float(((1 - ab[tt]) / ab[tt]).sqrt())
        return s * d.transform.net_scale * d.transform.b * d.transform.A
    return np.geomspace(flux_for_t(t_start), flux_for_t(max(1, t_end)), maxiter)


def run_one(d, y_np, psf, truth, args, mode, **over):
    params = dict(l1_thresh=args.l1_thresh, ramp_power=args.ramp_power,
                  period0=args.period0, period1=args.period1,
                  prox_steps=args.prox_steps, t_start=args.t_start,
                  t_end=args.t_end, reweight_period=args.reweight_period,
                  reweight_eps=args.reweight_eps,
                  reweight_start=args.reweight_start)
    params.update(over)
    sigmas = build_sigmas(d, args.maxiter, params.pop("t_start"),
                          params.pop("t_end"))
    g = HybridProx(d, sigmas, args.maxiter, mode=mode, nonneg=True, **params)

    y = snp.array(y_np)
    A = linop.Convolve(h=snp.array(psf.astype(np.float32)),
                       input_shape=y_np.shape, mode="same")
    f = loss.SquaredL2Loss(y=y, A=A)
    L0 = float(linop.operator_norm(A, maxiter=20) ** 2)
    Solver = AcceleratedPGM if args.accel else PGM
    kw = dict(f=f, g=g, L0=L0, x0=y, maxiter=args.maxiter,
              itstat_options={"display": False})
    if args.line_search:
        kw["step_size"] = LineSearchStepSize()
    solver = Solver(**kw)
    g.solver = solver
    x = np.asarray(solver.solve(), dtype=np.float64)
    x = np.clip(x, 0, None)

    # ---- photometry ----
    t_xy, _ = detect(truth, 5.0, 5, 4)
    r_xy, _ = detect(x, 5.0, 5, 4)
    res = {}
    for rad, tag in ((2.5, ""), (3.5, "_loose")):
        pairs = match(t_xy, r_xy, rad)
        res["completeness" + tag] = len(pairs) / max(len(t_xy), 1)
        res["spurious" + tag] = (len(r_xy) - len(pairs)) / max(len(r_xy), 1)
    c, _ = concentration(x)
    res.update(n_truth=len(t_xy), n_recon=len(r_xy), conc=c,
               flux=x.sum() / max(truth.sum(), 1e-30),
               rmse=float(np.sqrt(np.mean((x - truth) ** 2))),
               prior_iters=g.n_prior)
    return x, res


def _sig_std(a, iters=5, k=3.0):
    a = np.asarray(a, np.float64).ravel().copy()
    for _ in range(iters):
        m, s = np.median(a), np.std(a)
        keep = np.abs(a - m) < k * s
        if keep.sum() in (0, a.size):
            break
        a = a[keep]
    return float(np.std(a))


def show(ax, img, title):
    lw = max(_sig_std(img), 1e-30)
    ax.imshow(img, origin="lower", cmap="gray",
              norm=AsinhNorm(linear_width=lw, vmin=float(img.min()),
                             vmax=float(img.max())))
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def main():
    p = argparse.ArgumentParser(description="Blend the diffusion prior and L1 "
                                            "regularizers over the iterations")
    p.add_argument("--input", default="patches/blurry/fits/grid_00002_original.fits")
    p.add_argument("--truth", default="patches/sharp/fits/grid_00002_original.fits")
    p.add_argument("--psf-file", default="psf_true.fits")
    p.add_argument("--flux-scale", type=float, default=21.69,
                   help="divide the blurry input by this to reach SHARP flux "
                        "units (the space the prior was trained in)")
    p.add_argument("--ckpt", default="checkpoints/flat_cnn_stars_v2.pt")
    p.add_argument("--transform-json",
                   default="checkpoints/flat_cnn_stars_v2_transform.json")
    p.add_argument("--mode", default="linear",
                   choices=["linear", "strength", "spaced", "l1only", "prioronly",
                            "reweighted", "reweighted_spaced"])
    p.add_argument("--maxiter", type=int, default=300)
    p.add_argument("--t-start", type=int, default=50)
    p.add_argument("--t-end", type=int, default=5)
    p.add_argument("--prox-steps", type=int, default=1)
    p.add_argument("--l1-thresh", type=float, default=3.5e-7)
    p.add_argument("--ramp-power", type=float, default=1.0)
    p.add_argument("--period0", type=int, default=10)
    p.add_argument("--period1", type=int, default=50)
    p.add_argument("--reweight-period", type=int, default=50,
                   help="refresh the reweighted-L1 weights every N iters")
    p.add_argument("--reweight-eps", type=float, default=None,
                   help="eps in w=eps/(|x|+eps); smaller = more aggressive "
                        "de-biasing of bright pixels (default: --l1-thresh)")
    p.add_argument("--reweight-start", type=int, default=100,
                   help="run plain L1 for this many iters before reweighting "
                        "(the weights need a settled support estimate)")
    p.add_argument("--accel", action="store_true")
    p.add_argument("--line-search", action="store_true")
    p.add_argument("--sweep", action="store_true", help="run the built-in grid")
    p.add_argument("--out-dir", default="hybrid_out")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    d = DiffusionDenoiser(args.ckpt, args.transform_json)
    y_np = (fits.getdata(args.input).astype(np.float32) / args.flux_scale)
    truth = fits.getdata(args.truth).astype(np.float64)
    psf = fits.getdata(args.psf_file).astype(np.float64)
    psf = psf / psf.sum()

    print(f"input {args.input} / flux-scale {args.flux_scale}")
    print(f"psf   {args.psf_file}  ({psf.shape})")
    tc, tn = concentration(truth)
    print(f"truth: {tn} sources, concentration {tc:.3f}\n")

    hdr = (f"{'mode':<10}{'l1_thr':>9}{'ramp':>6}{'t0':>5}{'stp':>4}"
           f"{'compl':>7}{'spur':>7}{'cmpl3.5':>8}{'conc':>6}{'flux':>6}")
    if not args.sweep:
        print(hdr)
        x, r = run_one(d, y_np, psf, truth, args, args.mode)
        print(f"{args.mode:<10}{args.l1_thresh:9.1e}{args.ramp_power:6.1f}"
              f"{args.t_start:5d}{args.prox_steps:4d}"
              f"{r['completeness']:7.1%}{r['spurious']:7.1%}"
              f"{r['completeness_loose']:8.1%}{r['conc']:6.3f}{r['flux']:6.2f}")
        fits.PrimaryHDU(x.astype(np.float32)).writeto(
            os.path.join(args.out_dir, f"{args.mode}.fits"), overwrite=True)
        return

    # ---- built-in sweep ----
    results = []
    print(hdr, flush=True)
    grid = []
    for thr in (1e-7, 3.5e-7, 1e-6):
        for mode in ("linear", "strength", "spaced"):
            grid.append((mode, dict(l1_thresh=thr)))
    grid += [("l1only", dict(l1_thresh=t)) for t in (1e-7, 3.5e-7, 1e-6)]
    grid += [("prioronly", dict())]
    for mode, over in grid:
        x, r = run_one(d, y_np, psf, truth, args, mode, **over)
        thr = over.get("l1_thresh", args.l1_thresh)
        print(f"{mode:<10}{thr:9.1e}{args.ramp_power:6.1f}{args.t_start:5d}"
              f"{args.prox_steps:4d}{r['completeness']:7.1%}{r['spurious']:7.1%}"
              f"{r['completeness_loose']:8.1%}{r['conc']:6.3f}{r['flux']:6.2f}",
              flush=True)
        results.append((mode, thr, r, x))

    best = max(results, key=lambda z: z[2]["completeness"])
    print(f"\nBEST completeness: {best[0]} l1_thresh={best[1]:.1e} -> "
          f"{best[2]['completeness']:.1%}")
    fits.PrimaryHDU(best[3].astype(np.float32)).writeto(
        os.path.join(args.out_dir, "best.fits"), overwrite=True)


if __name__ == "__main__":
    main()
