"""
deconv_diffusion_pnp.py   (rewired from deconv_sparse_03.py)

Same SCICO proximal-gradient deconvolution as deconv_sparse_03.py -- L2 data
fidelity, AcceleratedPGM solver -- but the regularizer's PROXIMAL OPERATOR is
the trained flat-CNN diffusion denoiser (flat_cnn_diffusion.AsinhProx, the v2
model) instead of the hand-crafted non-negative L1 norm. This is Plug-and-Play:
the diffusion model is dropped straight into the `g.prox` slot of the solver.

Prox temperature schedule (the ask):
  * the prox "strength" IS the noise level injected before denoising (one knob);
  * it STARTS at the maximum training temperature -- the timestep T-1 that the
    diffusion model was trained on, i.e. the largest noise the prior ever saw;
  * and it DECREASES geometrically over the iterations down to a gentle floor.

The starting sigma is computed from the schedule/transform, not hardcoded:
  sigma_max = sigma_model(T-1) * net_scale * b * A          (flux units)

Input: a 2-D blurry observation as .fits or .npy (this is y). The forward
operator is a Gaussian PSF (--psf-sigma) or a kernel file, matching the blur.

Usage:
  python deconv_diffusion_pnp.py \
      --input convcheck/grid_00002_original_conv.fits \
      --truth patches/sharp/fits/grid_00002_original.fits \
      --psf-sigma 2.0 --maxiter 300 --out-dir diffusion_pnp_out
"""
from red_pnp_deconvolve import (TorchNorm, load_checkpoint, load_kernel,
                                gaussian_kernel, make_otf, parse_indices, show,
                                tweedie_chain)
from train_conditional_diffusion import cosine_alpha_bar
import argparse
import math
import os
from denoise_probe import DiffusionDenoiser
import numpy as np
from cond_denoiser import ConditionalDenoiser
import torch
from admm_diffusion_deconvolve import diffusion_denoise
import jax
# The diffusion prox bridges out to PyTorch and carries an annealing counter,
# so it cannot be JAX-traced. Disable jit globally: SCICO's solver step then
# runs eagerly on concrete arrays, and our prox sees real values. Slower in
# principle, but the torch denoiser dominates runtime at 64x64 anyway.
jax.config.update("jax_disable_jit", True)

import matplotlib
matplotlib.use("Agg")   # default: headless (final PNG only). Switched to an
                        # interactive backend by _enable_interactive() when
                        # --show-every is used.
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm


def _enable_interactive():
    """Switch to a GUI backend so per-iteration previews can be displayed.

    Returns True if an interactive backend was found. Without one (e.g. over
    a plain SSH session) plt.show() is a no-op, so we warn rather than
    silently running blind.
    """
    for backend in ("TkAgg", "QtAgg", "Qt5Agg", "GTK3Agg", "MacOSX"):
        try:
            matplotlib.use(backend, force=True)
            return True
        except Exception:
            continue
    return False
from xdesign import Foam, discrete_phantom

from scico import functional, linop, loss, metric, plot, random
from scico.optimize.admm import ADMM, LinearSubproblemSolver
from scico.util import device_info
plot.config_notebook_plotting()
import scico.numpy as snp

from scico.optimize import AcceleratedPGM, PGM
from scico.optimize.pgm import (AdaptiveBBStepSize, LineSearchStepSize,
                                PGMStepSize)
from flat_cnn_diffusion import AsinhProx
from pnp_deconvolve import load_model


# ----------------------------------------------------------------------------
# I/O helpers
# ----------------------------------------------------------------------------
def load_image(path):
    if path.endswith(".npy"):
        a = np.load(path)
    else:
        from astropy.io import fits
        a = fits.getdata(path)
    a = np.nan_to_num(np.asarray(a, dtype=np.float32).squeeze())
    if a.ndim != 2:
        raise ValueError(f"expected 2-D image, got {a.shape}")
    return a


def gaussian_kernel(sigma, truncate=4.0):
    r = max(1, int(truncate * sigma + 0.5))
    ax = np.arange(-r, r + 1)
    xx, yy = np.meshgrid(ax, ax)
    k = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    return (k / k.sum()).astype(np.float32)


# ----------------------------------------------------------------------------
# The diffusion denoiser wrapped as a SCICO regularizer functional.
# Its .prox is the PnP denoiser; the prior value is intractable (has_eval
# False), so the displayed objective is the data term only.
# ----------------------------------------------------------------------------
class DiffusionProx(functional.Functional):
    has_eval = False
    has_prox = True

    def __init__(self, prox_op: ConditionalDenoiser, sigmas: np.ndarray,
                 show_every: int = 0, alpha: int = 1.0,
                 l1_thresh: float = 1e-12):
        super().__init__()
        self._prox_op = prox_op            # AsinhProx (torch, flux space)
        self._sigmas = np.asarray(sigmas, dtype=np.float64)
        self._i = 0                        # annealing step counter
        self.calls = 0
        self.lin = functional.L1Norm()
        self.l1_thresh = float(l1_thresh)
        # Set to the solver after construction. The schedule MUST be indexed
        # by the solver's true iteration, not by the prox call count: a line
        # search (LineSearchStepSize) evaluates the prox several times per
        # iteration, which otherwise burns through the anneal 2x+ too fast
        # and leaves the whole back half clamped at the final temperature.
        self.solver = None
        # display the reconstruction every N iterations; 0 disables.
        # Each figure BLOCKS until the user closes it.
        self.show_every = int(show_every)
        self._last_shown = -1
        self.alpha = alpha

    def prox(self, v, lam=1.0, **kwargs):
        it = getattr(self.solver, "itnum", None)
        if it is None:
            it = self._i
        sig = float(self._sigmas[min(int(it), len(self._sigmas) - 1)])
        self._i += 1
        self.calls += 1
        v_np = np.asarray(v, dtype=np.float32)       # jax -> numpy (2-D)
        #v_np = np.arcsinh(v_np)
        t_max = max(int(self._prox_op.t_for_sigma_z(sig)), 1)
        ladder = np.unique(np.geomspace(1, t_max, 10).astype(int))[::-1]  # DESCENDING
        

            #out = np.arcsinh(out)

        # NOTE: the old hardcoded lam=1e-12 was ~1e-9 RELATIVE to typical
        # pixel values (~1e-3), i.e. no sparsification at all -- the prox was
        # effectively just a non-negativity projection, which is why bright
        # sources spread out. The tuned reweighted-L1 runs used ~8e-7.
        # PROXIMAL-GRADIENT SCALING: SCICO passes lam = 1/L (the step size).
        # The correct L1 prox is soft-threshold by tau*gamma, NOT tau alone.
        # Ignoring it makes the effective threshold depend on the step: with
        # --step-decay the step shrinks ~100x while a raw tau stays fixed, so
        # thresholding progressively overwhelms the gradient and the image
        # decays to zero (measured: 8e-7 gave 0.8% completeness).
        out = self.lin.prox(v=snp.clip(v_np, 0, None),
                            lam=1e-12 * self.l1_thresh)
        if it % ((int(it/30) + 1) * 5) == 0:
            # out_before  = out
            out = self._prox_op.denoise(out, y_flux = None, t=int(ladder[0]), add_noise = True)            # inject once
            # if np.min(out) != np.max(out):
            #     stretched = (out - np.min(out))/ (np.max(out) - np.min(out)) * np.max(out_before)
            #     out = np.clip(stretched, np.min(out), np.max(out_before))
        # for tt in ladder[1:]:
        #     out = self._prox_op.denoise(out, t=int(tt), add_noise=False)
        # if it > 650:
        #         out = self.alpha*self.lin.prox(v=snp.clip(v_np, 0, None), lam=lam/((1729.816**3))) + (1 - self.alpha)*self._prox_op.denoise(v_np, t=int(ladder[0]))
        # if it % ((int(it/20) + 1) * 3) != 0:
        #     #out = np.arcsinh(out)
        #     out = self.lin.prox(v=snp.clip(v_np , 0, None), lam=1e-12)
    
        #if it == 999:
             #out = self._prox_op.denoise(v_np, t=int(ladder[0]))


        #out = self.alpha*v_np + (1.0 - self.alpha)*out
        #out = np.sinh(out)
        #out = self._prox_op.denoise(v_np, sigma=sig, steps=8)   # 2-D in, 2-D out
        #out =  (1 - self.alpha)*out + self.alpha*self.lin.prox(v=snp.clip(v_np, 0, None), lam=lam/1729.816)
        #self.lin.prox(v=snp.clip((self.alpha*(v_np) + (1.0 - self.alpha)*out), 0, None), lam=lam/1729.816)

        if self.show_every and (int(it) != self._last_shown) and \
                (int(it) % self.show_every == 0):
            self._last_shown = int(it)
            self._preview(out, sig, int(it))
        return snp.array(out)

    def _preview(self, x, sig, it):
        """Show the current reconstruction; blocks until the window closes."""
        t = self._prox_op.schedule.sigma_to_t(
            self._prox_op.transform.sigma_flux_to_model(sig))
        fig, ax = plt.subplots(figsize=(6, 6))
        show(ax, x, f"iteration {it}   sigma={sig:.3e}  \n"
                    f"flux={x.sum():.4e}  max={x.max():.4e}"
                    f"\n[close this window to continue]")
        fig.tight_layout()
        plt.show()          # blocking: execution resumes when the user closes it
        plt.close(fig)


# ----------------------------------------------------------------------------
# Step-size control
# ----------------------------------------------------------------------------
class ScheduledStepSize(PGMStepSize):
    """Fixed-but-scheduled reciprocal step size L_k (step = 1/L_k).

    PGM's step is 1/L, so GROWING L over the iterations SHRINKS the step.
    Two knobs:

      scale : constant multiplier on L0. scale > 1 => smaller steps
              everywhere. Use this first if the residual plateaus in a noisy
              band instead of decreasing -- that band is the iterate bouncing
              around the optimum because the step is too large to settle.

      decay : how L grows over the run, from L0*scale to L0*scale*final.
              'none'   constant (SCICO default behaviour)
              'linear' L grows linearly  -- steady annealing
              'sqrt'   L ~ sqrt(k)       -- classic stochastic-approximation
                       rate, appropriate because our gradient IS stochastic
                       in general (and the RED term is non-convex)
              'cosine' slow at first, fast at the end -- keeps large steps
                       while the prior is still strong, then settles

    Why this matters here: the diffusion prior fades as t anneals down
    (D(x) -> x, so the RED gradient x - D(x) -> 0). Late in the run the data
    term is effectively unregularized on an ill-conditioned operator, which
    is exactly when a constant step starts oscillating. Shrinking the step
    over the run compensates.
    """

    def __init__(self, L0, scale=1.0, decay="none", maxiter=1, final=100.0):
        self.L0 = float(L0)
        self.scale = float(scale)
        self.decay = decay
        self.maxiter = max(int(maxiter), 1)
        self.final = float(final)

    def update(self, v):
        k = int(getattr(self.pgm, "itnum", 0))
        frac = min(k / max(self.maxiter - 1, 1), 1.0)
        if self.decay == "linear":
            m = 1.0 + (self.final - 1.0) * frac
        elif self.decay == "sqrt":
            m = (1.0 + k) ** 0.5
        elif self.decay == "cosine":
            m = 1.0 + (self.final - 1.0) * 0.5 * (1.0 - math.cos(math.pi * frac))
        else:
            m = 1.0
        return self.L0 * self.scale * m


# ----------------------------------------------------------------------------
# Data fidelity + RED, with a HAND-SUPPLIED gradient
# ----------------------------------------------------------------------------
class DataPlusRED:
    """f(x) = 0.5||Ax - y||^2 + (lam/2) * x^T (x - D(x))

    Why this is not built out of scico losses: `linop.Identity - D` cannot
    work, because (a) D is a torch model, not a scico Operator, and (b) the
    denoiser is NONLINEAR, so I - D is not a linear operator. Wrapping it in
    SquaredL2Loss(A=R) would also require JAX to differentiate through a
    PyTorch network.

    The way around both is RED's identity (Romano, Elad & Milanfar 2017):

        R(x) = 0.5 * x^T (x - D(x))      =>      grad R(x) = x - D(x)

    so the gradient never needs autodiff -- one denoiser call per step. PGM
    only ever asks f for .grad() and .__call__(), so a duck-typed object is
    enough.
    """

    # SCICO's optimizer introspects these before running; PGM only ever calls
    # .grad() and (if has_eval) .__call__().
    has_eval = True
    has_prox = False

    def __init__(self, y, A, denoiser, lam, sigmas, solver_ref=None,
                 y_cond=None, add_noise=False):
        self.y = y
        self.A = A
        self.d = denoiser
        self.lam = float(lam)
        self.sigmas = np.asarray(sigmas, dtype=np.float64)
        self.solver = solver_ref
        self._i = 0
        # blurry frame in ORIGINAL flux units, for a ConditionalDenoiser
        # (it divides by its own stored flux_ratio internally). None = the
        # unconditional DiffusionDenoiser.
        self.y_cond = y_cond
        # add_noise=False makes D DETERMINISTIC. RED assumes a denoiser, not
        # a sampler: with fresh noise injected on every call, x - D(x) is
        # random, the objective and the gradient disagree, and x^T(x - D(x))
        # flips sign -- the negative objectives.
        self.add_noise = bool(add_noise)
        self._cache = (None, None)     # (x bytes, residual) -- denoise once

    def _t_now(self):
        it = getattr(self.solver, "itnum", None)
        it = self._i if it is None else int(it)
        sig = float(self.sigmas[min(it, len(self.sigmas) - 1)])
        return max(int(self._t_from_sigma(sig)), 1)

    def _t_from_sigma(self, sig):
        # DiffusionDenoiser exposes t_from_sigma; ConditionalDenoiser works
        # in its own z-space and exposes t_for_sigma_z
        if hasattr(self.d, "t_from_sigma"):
            return self.d.t_from_sigma(sig)
        return self.d.t_for_sigma_z(sig / (self.d.b * self.d.A))

    def _resid(self, x):
        """x - D(x). Cached so __call__ and grad see the SAME denoise."""
        xn = np.asarray(x, dtype=np.float32)
        key = xn.tobytes()
        if self._cache[0] == key:
            return self._cache[1]
        kw = dict(t=self._t_now(), add_noise=self.add_noise)
        if self.y_cond is not None:
            kw["y_flux"] = self.y_cond
        dn = self.d.denoise((xn), **kw)
        r = snp.array(np.asarray(xn - dn, dtype=np.float32))
        self._cache = (key, r)
        return r

    def __call__(self, x):
        """Reported objective.

        NOTE: the second term is the NON-NEGATIVE surrogate
        (lam/2)||x - D(x)||^2, used for monitoring. The exact RED potential
        (lam/2) x^T(x - D(x)) is only a valid potential when D is
        non-expansive with a symmetric Jacobian and locally homogeneous --
        a diffusion denoiser satisfies none of these (at low t its Tweedie
        gain exceeds 1), so that inner product can legitimately go NEGATIVE
        and is useless as a convergence monitor. The GRADIENT we apply is
        still the standard RED one, lam*(x - D(x)).
        """
        r = self._resid(x)
        data = 0.5 * float(snp.sum((self.A(x) - self.y) ** 2))
        red = 0.5 * self.lam * float(snp.sum(r ** 2))
        return data + red

    def grad(self, x):
        self._i += 1
        return self.A.T(self.A(x) - self.y) + self.lam * self._resid(x)


# ----------------------------------------------------------------------------
# Temperature schedule anchored at the max training timestep
# ----------------------------------------------------------------------------
def build_sigma_schedule(schedule, transform, T, maxiter, t_end=5,
                         t_start=None, sigma_start=None, sigma_end=None):
    """Geometric flux-space sigma schedule for the prox temperature.

    The prox STRENGTH is the diffusion timestep t: it sets both the noise
    injected before denoising, std sqrt(1 - abar_t), and the level the
    denoiser runs at. Larger t = more noise = more prior, less data.
      t = T-1 (default): the max training temperature; the input is ~98%
          noise, so early iterates are almost entirely prior-driven.
      smaller t_start: keeps more of the current iterate, so the data term
          retains more influence from the outset.

    Specify the endpoints EITHER as timesteps (t_start/t_end) or directly
    as flux-space sigmas (sigma_start/sigma_end); sigmas take precedence.
    """
    ab = schedule.alpha_bars
    def flux_for_t(tt):
        tt = int(np.clip(tt, 0, T - 1))
        sigma_model = float(((1 - ab[tt]) / ab[tt]).sqrt())
        return sigma_model * transform.net_scale * transform.b * transform.A
    if t_start is None:
        t_start = T - 1                      # default: max training temp
    sig_start = float(sigma_start) if sigma_start else flux_for_t(t_start)
    sig_end = float(sigma_end) if sigma_end else flux_for_t(max(1, t_end))
    sigmas = np.geomspace(sig_start, sig_end, maxiter)
    return sigmas, sig_start, sig_end


# ----------------------------------------------------------------------------
# Display
# ----------------------------------------------------------------------------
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
    ax.set_title(title, fontsize=10)
    ax.axis("off")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(
        description="SCICO PnP deconvolution with the diffusion prox "
                    "(rewired deconv_sparse_03.py)")
    p.add_argument("--input", required=True, help="blurry observation .fits/.npy")
    p.add_argument("--truth", default=None, help="optional sharp reference")
    p.add_argument("--ckpt", default="checkpoints/flat_cnn_stars_v3_best.pt")
    p.add_argument("--transform-json",
                   default="checkpoints/flat_cnn_stars_v3_transform.json")
    p.add_argument("--psf-sigma", type=float, default=1.0)
    p.add_argument("--psf-file", default=None)
    p.add_argument("--maxiter", type=int, default=300)
    p.add_argument("--prox-steps", type=int, default=1,
                   help="AsinhProx internal steps (1 = one-step Tweedie)")
    p.add_argument("--t-start", type=int, default=150,
                   help="STARTING prox strength as a diffusion timestep "
                        "(default T-1 = max training temperature, ~98%% noise "
                        "injected). Lower it (e.g. 150, 80) to keep more of "
                        "the current iterate and let the data term lead.")
    p.add_argument("--t-end", type=int, default=5,
                   help="final annealing timestep (temperature floor)")
    p.add_argument("--sigma-start", type=float, default=None,
                   help="starting prox strength directly in FLUX units "
                        "(overrides --t-start)")
    p.add_argument("--sigma-end", type=float, default=None,
                   help="final prox strength in flux units (overrides --t-end)")
    p.add_argument("--no-accel", dest="accel", action="store_false",
                   help="use non-accelerated PGM (steadier with a stochastic "
                        "prox) instead of AcceleratedPGM")
    p.add_argument("--show-every", type=int, default=0,
                   help="display the reconstruction every N iterations; each "
                        "window BLOCKS until you close it (e.g. --show-every 5). "
                        "0 = off (headless, final PNG only).")
    p.add_argument("--step-size", choices=["fixed", "linesearch", "bb"],
                   default="fixed",
                   help="fixed = constant 1/L0 (REQUIRED for --red-weight; "
                        "see DataPlusRED). linesearch = LineSearchStepSize "
                        "(only valid when f and grad match, i.e. the plain "
                        "prox path). bb = adaptive Barzilai-Borwein.")
    p.add_argument("--l1-thresh", type=float, default=1e-12,
                   help="soft-threshold used by the prox when --red-weight 0. "
                        "The old hardcoded 1e-12 is ~1e-9 relative to typical "
                        "pixel values = NO sparsification (bright sources "
                        "spread). Tuned reweighted-L1 runs used 8e-7.")
    p.add_argument("--step-scale", type=float, default=1.0,
                   help="multiplier on L0; step = 1/(L0*scale). >1 SHRINKS "
                        "the step. Raise this first if the residual sits in "
                        "a noisy band instead of decreasing.")
    p.add_argument("--step-decay", choices=["none", "linear", "sqrt", "cosine"],
                   default="none",
                   help="grow L over the run so the step shrinks; helps the "
                        "iterate settle once the prior fades at low t")
    p.add_argument("--step-decay-final", type=float, default=100.0,
                   help="with linear/cosine decay: L ends at L0*scale*this")
    p.add_argument("--cond-ckpt", default=None,
                   help="use the CONDITIONAL model as D in the RED term "
                        "(train_conditional_diffusion.py checkpoint). The "
                        "blurry frame is fed as its conditioning channel. "
                        "Default None = unconditional flat-CNN denoiser.")
    p.add_argument("--red-noise", action="store_true",
                   help="inject noise inside D (default OFF). RED wants a "
                        "DENOISER, not a sampler: with noise on, x - D(x) is "
                        "random and the objective can go negative.")
    p.add_argument("--red-weight", type=float, default=0.0,
                   help="lambda for the RED term (lam/2)*x^T(x - D(x)) in the "
                        "SMOOTH part f, with gradient lam*(x - D(x)). >0 "
                        "switches the prior from the prox slot into f and "
                        "makes g plain non-negativity. 0 = old prox behaviour.")
    p.add_argument("--out-dir", default="diffusion_pnp_out")
    p.add_argument("--alpha", type=float, default = 1.0)
    args = p.parse_args()

    if args.show_every > 0:
        if _enable_interactive():
            print(f"[preview] showing the reconstruction every "
                  f"{args.show_every} iterations "
                  f"(backend {matplotlib.get_backend()}); "
                  f"close each window to continue")
        else:
            print("[preview] WARNING: no interactive matplotlib backend "
                  "available -- previews cannot be displayed. Install a GUI "
                  "backend (e.g. tkinter/PyQt) or drop --show-every.")
            args.show_every = 0
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, schedule, transform, cfg = load_model(args.ckpt, args.transform_json,
                                                 device)
    T = cfg["timesteps"]
    prox_op = ConditionalDenoiser(ckpt_path = '/home/alex/noir_ml/mycode/checkpoints_cond_diffusion/best.pt', device = device) 
    #prox_op = AsinhProx(model, schedule, transform, n_steps=args.prox_steps)
    y_np = np.load(args.input)[0][0]
    #y_np = load_image(args.input).astype(np.float32)
    psf = load_image(args.psf_file) if args.psf_file else gaussian_kernel(args.psf_sigma)
    psf = psf / psf.sum()

    # SCICO forward operator + L2 data fidelity (same as the reference)
    y = snp.array(y_np)
    A = linop.Convolve(h=snp.array(psf), input_shape=y_np.shape, mode="same")
    #y = A(y_np).astype(np.float32)
    #y, key = scico.random.poisson(A(y_np)) 
    y = y.astype(np.float32) #flux difference
    sigmas, sig_start, sig_end = build_sigma_schedule(
        schedule, transform, T, args.maxiter, t_end=args.t_end,
        t_start=args.t_start, sigma_start=args.sigma_start,
        sigma_end=args.sigma_end)
    # f = data fidelity + RED (gradient supplied by hand; see DataPlusRED).
    # NOTE: with RED active the prior already acts through f, so g must NOT
    # also be the diffusion prox -- that would apply the prior twice. Use a
    # plain non-negativity / L1 prox instead.
    if args.red_weight > 0:
        red_d, y_cond = prox_op, None
        if args.cond_ckpt:
            # NOTE: no local `from cond_denoiser import ConditionalDenoiser`
            # here. A local import would make the name LOCAL to main() for the
            # whole function, shadowing the module-level import at the top and
            # raising UnboundLocalError at any earlier use (line ~492).
            red_d = ConditionalDenoiser(args.cond_ckpt, device)
            # the conditional model needs the RAW blurry frame; it divides by
            # its own stored flux_ratio internally
            y_cond = load_image(args.input).astype(np.float32)
            print(f"RED denoiser: CONDITIONAL {args.cond_ckpt} "
                  f"(flux_ratio={red_d.flux_ratio:.4f}, "
                  f"p_uncond={red_d.p_uncond})")
        f = DataPlusRED(y, A, red_d, args.red_weight, sigmas,
                        y_cond=y_cond, add_noise=args.red_noise)
        g = DiffusionProx(prox_op, sigmas, show_every=args.show_every,
                          alpha=args.alpha, l1_thresh=args.l1_thresh)
        print(f"Objective: 0.5||Ax-y||^2 ;  g = L1(thresh={args.l1_thresh:g})"
              f" + nonneg")
        print(f"Objective: 0.5||Ax-y||^2 + ({args.red_weight}/2)||x - D(x)||^2"
              f"   [RED gradient = x - D(x)];  g = non-negativity")
    else:
        f = loss.SquaredL2Loss(y=y, A=A)
        g = DiffusionProx(prox_op, sigmas, show_every=args.show_every,
                          alpha=args.alpha, l1_thresh=args.l1_thresh)
        print(f"Objective: 0.5||Ax-y||^2 ;  g = L1(thresh={args.l1_thresh:g})"
              f" + nonneg")

    print(f"Input {args.input}  shape {y_np.shape}")
    print(f"Prox: diffusion denoiser (v2, n_steps={args.prox_steps})")
    # report the schedule in terms of what the prox actually does: the
    # timestep it maps to and the noise std injected at that timestep
    def describe(sig):
        tt = schedule.sigma_to_t(transform.sigma_flux_to_model(sig))
        ab = float(schedule.alpha_bars[tt])
        return tt, (1 - ab) ** 0.5, ab ** 0.5
    t0, n0, s0 = describe(sig_start)
    t1, n1, s1 = describe(sig_end)
    print(f"Temperature (prox strength = injected-noise level):")
    print(f"  start sigma={sig_start:.4e} -> t={t0}"
          f"{' (MAX training temp)' if t0 >= T - 1 else ''}: "
          f"injects noise std {n0:.3f}, keeps signal {s0:.3f}")
    print(f"  end   sigma={sig_end:.4e} -> t={t1}: "
          f"injects noise std {n1:.3f}, keeps signal {s1:.3f}")
    print(f"  decreasing geometrically over {args.maxiter} iters")
    print(f"Solver: {'AcceleratedPGM' if args.accel else 'PGM'}")

    # --- step-size rule -----------------------------------------------------
    # A LINE SEARCH is invalid for the RED path: it tests the majorization
    #   f(x+) <= f(v) + <grad(v), x+ - v> + (L/2)||x+ - v||^2
    # which requires f and grad to be a matching pair. Ours are not -- grad is
    # the RED gradient lam*(x - D(x)) while f reports the surrogate
    # (lam/2)||x - D(x)||^2 (whose true gradient carries an (I - J_D)^T factor).
    # The test then never passes, L doubles every failure, the step size 1/L
    # collapses, and the iterate FREEZES (residual -> 1e-18). A neural denoiser
    # is not globally L-smooth in any case, so a fixed step is the honest choice.
    if args.step_size == "linesearch":
        step_kw = {"step_size": LineSearchStepSize()}
        if args.red_weight > 0:
            print("[warn] --step-size linesearch with --red-weight: f and grad "
                  "are inconsistent, expect L to blow up and the iterate to "
                  "stall. Use 'fixed'.")
    elif args.step_size == "bb":
        step_kw = {"step_size": AdaptiveBBStepSize()}
    else:
        step_kw = {}                      # filled in below, once L0 is known
    L0 = linop.operator_norm(A, maxiter=20) ** 2
    if args.step_size == "fixed":
        step_kw = {"step_size": ScheduledStepSize(
            float(L0), scale=args.step_scale, decay=args.step_decay,
            maxiter=args.maxiter, final=args.step_decay_final)}
        print(f"Step size: 1/(L0*{args.step_scale:g}) with decay="
              f"{args.step_decay} (final x{args.step_decay_final:g}); "
              f"L0={float(L0):.4g}")
    Solver = AcceleratedPGM if args.accel else PGM
    solver = Solver(f=f, g=g, L0=float(L0), x0=y,
                    maxiter=args.maxiter, step_size=LineSearchStepSize(),
                    itstat_options={"display": True, "period":50})
    print(f"\nSolving ({args.maxiter} iters)...")
    # let whichever component carries the anneal index by solver iteration
    if hasattr(g, "solver"):
        g.solver = solver
    if hasattr(f, "solver"):
        f.solver = solver
    x = np.asarray(solver.solve(), dtype=np.float64)
    hist = solver.itstat_object.history(transpose=True)
    # only the DiffusionProx counts calls; NonNegativeIndicator (used in the
    # RED path, where the prior lives in f instead) has no counter
    if hasattr(g, "calls"):
        print(f"[check] prox called {g.calls} times over {args.maxiter} iters "
              f"({g.calls / max(args.maxiter, 1):.1f}x per iter; >1 means the "
              f"line search re-evaluates it). Anneal is indexed by iteration, "
              f"so it spans the full run regardless.")
     
    base = os.path.splitext(os.path.basename(args.input))[0]
    from astropy.io import fits as afits
    afits.PrimaryHDU(x.astype(np.float32)).writeto(
        os.path.join(args.out_dir, f"{base}_diffpnp.fits"), overwrite=True)
    np.save(os.path.join(args.out_dir, f"{base}_diffpnp.npy"), x.astype(np.float32))

    res = float(np.linalg.norm(np.asarray(A(snp.array(x.astype(np.float32)))) - y_np)
                / max(np.linalg.norm(y_np), 1e-30))
    print(f"\n[result] ||Cx - y|| / ||y|| = {res:.4f}")
    truth = None
    if args.truth:
        #truth = load_image(args.truth).astype(np.float64)
        truth = np.load(args.truth)[:][0][0]
        print(f"[result] flux(x)/flux(truth) = {x.sum()/max(truth.sum(),1e-30):.4f}")
        print(f"[result] RMSE(x, truth)      = {float(np.sqrt(np.mean((x-truth)**2))):.4e}")
    # figure
    npan = 3 if truth is not None else 2
    fig, ax = plt.subplots(1, npan + 1, figsize=(4 * (npan + 1), 4))
    show(ax[0], y, "blurry input y")
    show(ax[1], x, f"diffusion-PnP deconv\n({args.maxiter} it, anneal t={T-1}->{args.t_end})")
    if truth is not None:
        show(ax[2], truth, "true sharp")
    try:
        ax[-1].semilogy(np.asarray(hist.Residual))
        ax[-1].set_title("PGM residual", fontsize=9)
    except Exception:
        ax[-1].axis("off")
    ax[-1].set_xlabel("iteration")
    fig.tight_layout()
    png = os.path.join(args.out_dir, f"{base}_diffpnp.png")
    fig.savefig(png, dpi=140)
    plt.close(fig)
    print(f"\nWrote {os.path.join(args.out_dir, base + '_diffpnp.fits')}")
    print(f"Wrote {png}")


if __name__ == "__main__":
    main()
