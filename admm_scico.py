#!/usr/bin/env python3
"""ADMM deconvolution with a conditional-diffusion prox prior, driven by SCICO.

    min_x  (1/2)||A x - b||^2  +  lam * R(x)  [ + iota_{x >= 0}(x) ]

R has no closed form; it is defined implicitly by its proximal operator, which
is a truncated reverse diffusion chain (Tweedie / DDIM) run in the dataset's
normalized domain.

DOMAIN CONVENTION (this is the thing that was wrong before):
  - The SCICO variable x, the measurement b, the PSF, and the ADMM splitting
    all live in FLUX units.
  - The diffusion model lives in the ideal_norm NORMALIZED domain, and the
    conditioning image lives in the obs_norm normalized domain.
  - CondDenoise.prox is the only place the two meet: it maps flux -> normalized
    on entry and back on exit, and it converts the ADMM noise level from flux
    units into normalized units before matching it to a timestep.

Because the normalization is nonlinear-capable and applied inside prox, the
SCICO operator C is the identity. See --check-linearity.

THE CONVERSION IS THE WHOLE BALLGAME. It was previously done with the SECANT
inverse(1) - inverse(0), which for this asinh norm is 1780, against a true
local slope of ~0.14-0.27 where the pixels actually live. Everything then
divided by a number 1.3e4 too large, the matched timestep pinned at t_min for
every sane lam/rho, and the reverse chain ran as a near-identity -- the script
was doing nonnegative least squares with a diffusion model bolted on that never
fired. Fixing it alone is worth +11 dB and +0.26 concentration. See
--norm-scale-mode, and `local_slope`.

Tuned defaults (8-16 m31bK50 val patches, scored by admm_scico_tune.py against
ml-decon's completeness_analysis):

    method                     compl   spur   flux  sct68   conc
    blurred input               8.4%     --  0.630  0.411  0.066
    as shipped (broken scale)  64.3%   5.9%  0.816  0.309  0.664
    defaults below             79.4%   8.0%  0.962  0.107  0.746
    truth                      88.3%     --  1.000     --  0.749

(16 val patches, 1766 sources. Three things carried that: the domain fix above,
--renoise (the single best switch; it improves every metric at once), and a
light flux-domain --l1 on a STIFF split (--rho 10). Note that rho trades
sharpness against photometry -- see --rho -- and that L1 only helps when rho is
large; at rho 0.1 it costs 8pp of completeness. Debiasing the L1 shrinkage does
NOT work here at any support cut; see `debias` for the measured numbers.)

RETURN THE z ITERATE, NOT x. Only z has passed through a prox, so only z
satisfies --nonneg and --l1; x is the raw data-fidelity solve and carries 4.3%
negative pixels down to -13.7 background sigma. See --output.

KEEP --conv-mode same. --conv-mode circular --subproblem circulant makes the
x-update the exact single Fourier solve the hand-rolled FFT ADMM uses, and it
is 23x faster on that step (2.7 ms vs 62.4 ms), but it COSTS 4.1pp of
completeness (79.4 -> 75.3) and nearly doubles the per-star scatter (0.107 ->
0.206). The patches are cut out of a larger field and are not periodic, so a
circular forward operator mismodels the boundary and the error propagates
inward. Comparing forward-model residuals on the cropped interior does NOT
reveal this -- the two operators agree to 5 digits there; only the end-to-end
catalogue metrics do. The speed is irrelevant anyway: model calls dominate at
~48 s/patch against ~4 s/patch for the whole x-update difference.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm

# MUST precede any scico/jax array creation: JAX silently DOWNCASTS float64 to
# float32 unless x64 is enabled, which would truncate the prox operator's
# float64 output back to float32 on every ADMM iteration (see to_torch/to_jax).
import jax
jax.config.update("jax_enable_x64", True)

import scico.numpy as snp
from scico import functional, linop, loss, metric
from scico.optimize.admm import (ADMM, CircularConvolveSolver,
                                 LinearSubproblemSolver)
from scico.util import device_info

from red_pnp_deconvolve import (TorchNorm, load_checkpoint, load_kernel,
                                gaussian_kernel, parse_indices, sig_std,
                                tweedie_chain)
from cond_sample_npy import find_peaks, concentration
from train_conditional_diffusion import cosine_alpha_bar


# --------------------------------------------------------------------------
# schedule helpers
# --------------------------------------------------------------------------

def sigma_of_t(alpha_bar: torch.Tensor) -> torch.Tensor:
    """Noise-to-signal level in the Tweedie parameterization.

    x_t = sqrt(abar_t) * (x_0 + sigma(t) * eps),  so sigma(t) = sqrt((1-abar)/abar).
    This is the quantity that must be compared against the ADMM noise level.
    """
    return torch.sqrt((1.0 - alpha_bar) / alpha_bar.clamp_min(1e-12))


def t_for_sigma(sigmas: torch.Tensor, sigma: float, t_max: int, t_min: int) -> int:
    """Nearest timestep whose schedule sigma matches `sigma`, clamped to [t_min, t_max]."""
    t = int(torch.argmin((sigmas - float(sigma)).abs()).item())
    return int(np.clip(t, t_min, t_max))


def local_slope(norm: TorchNorm, z: float, device: torch.device) -> float:
    """d(flux)/d(normalized) evaluated AT z, by central difference.

    This must be a LOCAL derivative, not a secant across [0, 1]. For the
    m31bK50 ideal norm the asinh s-span is 13.3, so inverse(1) - inverse(0) is
    1780 while the true slope where the pixels actually live (z ~ 0.05) is
    0.140 -- a factor of 1.3e4. Using the secant drives the converted sigma
    below sigma(t=1) for every sane lam/rho, the timestep lookup pins at t_min,
    and the reverse chain degenerates to the identity: the run silently
    becomes plain nonnegative least squares with no prior at all.
    """
    h = 1e-3
    za = torch.full((1,), z - h, device=device)
    zb = torch.full((1,), z + h, device=device)
    return float((norm.inverse(zb) - norm.inverse(za)).item()) / (2 * h)


def norm_scale_for(norm: TorchNorm, ref_img: torch.Tensor, mode: str,
                   device: torch.device):
    """Flux-per-normalized-unit to use when converting the ADMM sigma.

    Returns (scale, z_ref, nonlinearity).

    `mode`:
      local   -- slope at the MEDIAN normalized level of `ref_img`, i.e. the
                 sky background. That is the regime a scalar noise level
                 describes, and it is the only place the schedule's sigma is
                 meaningful. Default.
      secant  -- the old inverse(1) - inverse(0) behaviour, kept only so the
                 broken runs are reproducible.
      unit    -- no conversion (scale = 1). Reproduces admm_diffusion_
                 deconvolve / admm_tune, which feed sqrt(lam/rho) straight to
                 the timestep lookup as if it were already normalized. lam
                 then carries the units.

    `nonlinearity` is how much the slope changes between the background level
    and the bright end; for an asinh norm it is enormous by construction, and
    it is the honest statement that ONE scalar sigma cannot describe this
    prior everywhere.
    """
    z_ref = float(torch.median(norm.forward(ref_img)).item())
    s_bg = local_slope(norm, z_ref, device)
    s_hi = local_slope(norm, min(z_ref + 0.3, 0.99), device)
    nonlin = abs(s_hi - s_bg) / max(abs(s_bg), 1e-12)
    if mode == "unit":
        return 1.0, z_ref, nonlin
    if mode == "secant":
        za, zb = torch.zeros(1, device=device), torch.ones(1, device=device)
        return float((norm.inverse(zb) - norm.inverse(za)).item()), z_ref, nonlin
    return s_bg, z_ref, nonlin


def to_torch(v, device: torch.device) -> torch.Tensor:
    """SCICO/JAX array (H, W) -> torch tensor (1, 1, H, W). float64."""
    return torch.from_numpy(np.asarray(v, dtype=np.float64))[None, None].to(device)


def to_jax(t: torch.Tensor):
    """torch tensor (1, 1, H, W) -> SCICO/JAX array (H, W). float64.

    Both directions are float64 so the prox operator's value is not truncated
    crossing the framework boundary twice per ADMM iteration. Requires the
    jax_enable_x64 set at import.
    """
    return snp.array(t.detach().squeeze(0).squeeze(0).double().cpu().numpy())


# --------------------------------------------------------------------------
# the functional
# --------------------------------------------------------------------------

class CondDenoise(functional.Functional):
    """Conditional-diffusion prior exposed to SCICO through its prox only.

    has_eval is False because the implicit prior has no closed-form value. SCICO
    handles that by omitting the objective column from itstat -- it is not an
    error, but it does mean the run has no scalar to monitor beyond the residuals.
    """

    has_eval = False
    has_prox = True

    def __init__(self, model, alpha_bar, ideal_norm, y_cond, generator, *,
                 lam=0.01, n_steps=8, guidance=1.0, t_min=1, t_max=75,
                 has_null=False, eta=0.0, renoise=True, clamp=(0.0, 50.0),
                 norm_scale=1.0, device=None):
        super().__init__()
        self.model = model
        self.alpha_bar = alpha_bar
        self.sigmas = sigma_of_t(alpha_bar)
        self.ideal_norm = ideal_norm
        self.y_cond = y_cond          # torch, obs_norm domain, shape (1, 1, H, W)
        self.generator = generator
        self.lam = float(lam)
        self.n_steps = int(n_steps)
        self.guidance = float(guidance)
        self.t_min = int(t_min)
        self.t_max = int(t_max)
        self.has_null = bool(has_null)
        self.eta = float(eta)
        self.renoise = bool(renoise)
        self.clamp = clamp
        self.norm_scale = float(norm_scale)   # flux per normalized unit
        self.device = device
        self.last_t = None                    # for logging

    @torch.no_grad()
    def prox(self, v, lam=1.0, **kwargs):
        """Approximate prox of lam_prior * R at v, with step size `lam`.

        SCICO calls this as prox(v, 1/rho), so the ADMM subproblem is

            argmin_z  lam_prior * R(z) + (1 / (2*lam)) ||z - v||^2

        and the noise-variance-matching heuristic gives, IN FLUX UNITS,
            sigma_flux = sqrt(lam_prior * lam) = sqrt(lam_prior / rho).

        The step size comes from the SOLVER, not from a stored copy of rho, so
        rho continuation stays consistent automatically.

        The diffusion schedule is calibrated in the normalized domain, so the
        level must be divided by the normalization scale before the timestep
        lookup. Skipping that conversion is what makes a run silently
        over- or under-regularize.
        """
        sigma_flux = float(np.sqrt(max(self.lam, 1e-12) * max(float(lam), 1e-12)))
        sigma_z = sigma_flux / max(self.norm_scale, 1e-12)

        t0 = t_for_sigma(self.sigmas, sigma_z, self.t_max, self.t_min)
        self.last_t = t0

        v_t = to_torch(v, self.device)
        z = self.ideal_norm.forward(v_t)
        z0 = tweedie_chain(self.model, z, self.y_cond, t0, self.n_steps,
                           self.alpha_bar, guidance=self.guidance,
                           has_null=self.has_null, eta=self.eta,
                           generator=self.generator, clamp=self.clamp,
                           renoise=self.renoise)
        return to_jax(self.ideal_norm.inverse(z0))


class NonNegL1(functional.Functional):
    """iota_{x >= 0}(x) + weight * ||x||_1, as ONE ADMM block.

    On the nonnegative orthant |x| = x, so the prox of the sum is exact and
    cheap:  prox(v, lam) = relu(v - weight * lam).

    weight = 0 makes this EXACTLY the nonnegativity projection. That is the
    whole trick behind the schedule: the second block does not get swapped out
    for an L1 term, it continuously becomes one as `weight` is raised off zero,
    so there is no discontinuity in the operator the iteration sees.

    `weight` is a plain attribute rather than a ScaledFunctional wrapper
    because it has to be mutable mid-run; `w * functional.L1Norm()` bakes the
    scale in at construction.
    """

    has_eval = True
    has_prox = True

    def __init__(self, weight: float = 0.0):
        self.weight = float(weight)
        super().__init__()

    def __call__(self, x):
        return snp.where(snp.any(x < 0), snp.inf,
                         self.weight * snp.sum(snp.abs(x)))

    def prox(self, v, lam=1.0, **kwargs):
        return snp.maximum(v - self.weight * lam, 0.0)


class WeightedL1(functional.Functional):
    """weight * ||x||_1 with a mutable weight, for use with a non-identity C.

    Delegates to SCICO's L1Norm so BlockArray inputs (e.g. the output of
    FiniteDifference) are handled correctly.
    """

    has_eval = True
    has_prox = True

    def __init__(self, weight: float = 0.0):
        self.weight = float(weight)
        self._l1 = functional.L1Norm()
        super().__init__()

    def __call__(self, x):
        return self.weight * self._l1(x)

    def prox(self, v, lam=1.0, **kwargs):
        return self._l1.prox(v, self.weight * lam)


def l1_schedule(i: int, iters: int, w_final: float, ramp: float) -> float:
    """Linear homotopy 0 -> w_final over the first `ramp` fraction of the run.

    Held constant afterwards. The hold matters: a g that changes every
    iteration makes the ADMM operator time-varying, which voids the
    convergence argument. Ramping early and freezing late means the iteration
    spends its tail on a FIXED problem.
    """
    if w_final <= 0.0:
        return 0.0
    end = max(1.0, ramp * iters)
    return float(w_final * min(1.0, i / end))


# --------------------------------------------------------------------------
# solver plumbing
# --------------------------------------------------------------------------

def set_rho(solver: ADMM, rho_list) -> None:
    """Change the ADMM penalties mid-run and rebuild the x-step system.

    LinearSubproblemSolver caches A^T A + sum_i rho_i C_i^T C_i at init, so the
    cached operator must be rebuilt or the continuation silently does nothing.
    """
    solver.rho_list = [float(r) for r in rho_list]
    ss = getattr(solver, "subproblem_solver", None)
    if ss is not None and hasattr(ss, "internal_init"):
        ss.internal_init(solver)


def run(solver: ADMM, prior: CondDenoise, iters: int, *, rho_scale=1.0,
        lam_scale=1.0, eta_end=None, avg_last=0, log_every=5, sparsity=None,
        l1_final=0.0, l1_ramp=0.7, output="x"):
    """Outer loop. Uses step() rather than solve() so rho continuation, eta
    annealing, the L1 homotopy and Polyak averaging are all possible.

    `output` picks WHICH ADMM variable is returned, and this is a real choice,
    not bookkeeping:
      x -- the data-fidelity iterate, the CG solution. Consistent with A and b.
      z -- z_list[0], the prior iterate: the last thing the reverse chain
           emitted, so it lies on the model's manifold and is sharper, but it
           has only the split constraint tying it to the data.
    They do not converge to each other here, because the z-update is a
    stochastic non-contractive operator and the split residual never goes to
    zero (see --avg-last). Returning x when avg_last=0 and mean(z) when
    avg_last>0 -- which is what this function used to do -- silently changed
    both the variable AND the averaging at once, making --avg-last look far
    more effective than it is.
    """
    simple = (rho_scale == 1.0 and lam_scale == 1.0 and eta_end is None
              and avg_last == 0 and output == "x"
              and not (sparsity is not None and l1_final > 0.0))
    if simple:
        x = solver.solve()
        return x, solver.itstat_object.history(transpose=True)

    eta0, lam0 = prior.eta, prior.lam
    z_acc, n_acc = None, 0
    hist = {"prim": [], "dual": [], "t": [], "rho": [], "w": []}

    for i in range(iters):
        if eta_end is not None and iters > 1:
            prior.eta = eta0 + (float(eta_end) - eta0) * (i / (iters - 1))
        if sparsity is not None:
            sparsity.weight = l1_schedule(i, iters, l1_final, l1_ramp)
        w_now = float(sparsity.weight) if sparsity is not None else 0.0

        solver.step()

        prim = float(solver.norm_primal_residual())
        dual = float(solver.norm_dual_residual())
        hist["prim"].append(prim)
        hist["dual"].append(dual)
        hist["t"].append(prior.last_t)
        hist["rho"].append(solver.rho_list[0])
        hist["w"].append(w_now)

        if avg_last and i >= iters - avg_last:
            v = solver.x if output == "x" else solver.z_list[0]
            z_acc = v if z_acc is None else z_acc + v
            n_acc += 1

        if log_every and (i % log_every == 0 or i == iters - 1):
            print(f"  it {i:3d}  prim {prim:.3e}  dual {dual:.3e}  "
                  f"t0 {prior.last_t:3d}  rho {solver.rho_list[0]:.3g}  "
                  f"eta {prior.eta:.2f}  l1w {w_now:.3g}")

        if rho_scale != 1.0 and i < iters - 1:
            set_rho(solver, [r * rho_scale for r in solver.rho_list])
        if lam_scale != 1.0 and i < iters - 1:
            # Anneal the PRIOR STRENGTH alone. sigma = sqrt(lam/rho), so this
            # walks the matched timestep down at FIXED rho -- the pure
            # "decreasing step" schedule, decoupled from the split stiffness
            # that --rho-scale changes at the same time.
            prior.lam *= lam_scale

    prior.eta, prior.lam = eta0, lam0
    # Only the OUTPUT is averaged; the recursion itself is untouched.
    last = solver.x if output == "x" else solver.z_list[0]
    x = (z_acc / n_acc) if n_acc else last
    return x, hist


def debias(x, b, A, iters=200, thresh=0.0, nonneg=True, thresh_mad=0.0):
    """Refit amplitudes against the data with the L1 SUPPORT held fixed.

    Soft thresholding biases every surviving amplitude DOWN by roughly the
    threshold, and here that bias is the single thing standing between the
    sparse configs and usable photometry. Measured on 8 patches, --l1 2.0 at
    rho 3 lifts completeness to 80.9% and concentration to 0.793 (past the
    truth's own 0.773, i.e. slightly OVER-sharpened) while dragging the
    forced-aperture flux ratio down to 0.685 with only 3.2% of stars within
    10%. Its floor_frac is 6.87% against the truth's 7.37%, so the background
    is being zeroed correctly -- the support is right and only the amplitudes
    are wrong.

    So: freeze the support, drop the L1 term entirely, and run projected
    gradient on the pure least-squares objective restricted to it. This is the
    standard LASSO debiasing step. It costs no model calls, only FFTs.

    The step size is 1 because L = lambda_max(A^T A) = max|OTF|^2 = 1 for a
    PSF normalized to unit sum (the maximum of the OTF is its DC term).

    MEASURED RESULT: this does not work on m31bK50, at ANY support cut. It is
    kept because the negative result is worth not rediscovering. Against the
    rho=10 / --l1 1.0 baseline (compl 76.1%, flux 0.839, sct68 0.236, conc
    0.761), sweeping `thresh_mad` over 8 patches gives

        cut     compl   flux   sct68   conc
        0.5     63.2%   0.912  0.373   0.700
        1.0     64.5%   1.330  0.509   0.701
        3.0     84.0%   1.417  0.586   0.741
        6.0     73.8%   1.392  0.579   0.807

    There is no good setting. A LOOSE cut makes the refit an essentially
    unregularized deconvolution, which re-broadens each source and merges it
    with its neighbours; a TIGHT cut excludes the source wings, so the
    surviving core pixels have to account for the whole neighbourhood's flux
    and inflate by ~40%. Both failures are the same underlying fact: every M31
    patch is confusion-limited, so "refit the amplitudes on this support" is
    not a well-posed per-source question -- neighbouring sources trade flux
    freely. The per-star scatter more than doubles (0.236 -> 0.5-0.6) in every
    variant, which is the tell: debiasing here buys a median closer to (or
    past) 1 by paying variance, and the variance is what actually limits the
    photometry.

    The L1 shrinkage bias is therefore better left in and calibrated out as a
    zero-point than removed by refitting.
    """
    if thresh_mad > 0.0:
        xn = np.asarray(x)
        mad = 1.4826 * float(np.median(np.abs(xn - np.median(xn))))
        thresh = max(float(thresh), thresh_mad * mad)
    S = x > thresh
    z = snp.where(S, x, 0.0)
    for _ in range(int(iters)):
        z = z - A.T @ (A @ z - b)
        z = snp.where(S, z, 0.0)
        if nonneg:
            z = snp.maximum(z, 0.0)
    return z


def build_solver(b, A, prior, rho, iters, nonneg, cg_tol, cg_maxiter,
                 l1_weight=0.0, l1_domain="flux", display=True,
                 subproblem="cg"):
    """Returns (solver, sparsity_functional_or_None).

    The second splitting block starts life as a pure constraint/projection and
    the caller ramps its weight. The prior handles structure; this block
    handles the physical constraint and the sparsity, so the diffusion chain is
    never asked to enforce either.
    """
    f = loss.SquaredL2Loss(y=b, A=A)
    # input_dtype must follow b: scico linops default to float32 and then
    # REJECT the float64 iterates ("Dtype error: expected float32, got
    # float64") the moment jax_enable_x64 is on.
    C = linop.Identity(b.shape, input_dtype=b.dtype)

    g_list = [prior]
    C_list = [C]
    rho_list = [float(rho)]
    sparsity = None

    if l1_domain == "flux":
        # Fused block: nonnegativity and L1 share one prox, so no extra
        # splitting variable and no extra CG conditioning cost.
        if nonneg:
            block = NonNegL1(0.0)
        elif l1_weight > 0.0:
            block = WeightedL1(0.0)
        else:
            block = None
        if block is not None:
            if l1_weight > 0.0:
                sparsity = block
            g_list.append(block)
            C_list.append(C)
            rho_list.append(float(rho))
    else:
        # Gradient domain: L1 of the finite difference is anisotropic TV. Here
        # C finally stops being the identity, which is the case worth using it
        # for -- it penalizes structure rather than absolute flux, so it does
        # not fight the diffuse background the way flux-domain L1 does.
        if nonneg:
            g_list.append(NonNegL1(0.0))
            C_list.append(C)
            rho_list.append(float(rho))
        if l1_weight > 0.0:
            sparsity = WeightedL1(0.0)
            g_list.append(sparsity)
            C_list.append(linop.FiniteDifference(input_shape=b.shape,
                                                 input_dtype=b.dtype,
                                                 circular=True))
            rho_list.append(float(rho))

    # 'circulant' makes the x-update an EXACT single Fourier solve instead of a
    # truncated CG, which is precisely what the hand-rolled FFT ADMM in
    # admm_diffusion_deconvolve.py does. It requires A to be a CircularConvolve
    # (so --conv-mode circular) and every C_i to be shift invariant -- Identity
    # and FiniteDifference both qualify, so it covers every configuration this
    # script builds.
    if subproblem == "circulant":
        sps = CircularConvolveSolver()
    else:
        sps = LinearSubproblemSolver(
            cg_kwargs={"tol": cg_tol, "maxiter": cg_maxiter})

    solver = ADMM(
        f=f,
        g_list=g_list,
        C_list=C_list,
        rho_list=rho_list,
        x0=b,                       # flux-domain warm start; A.T @ b is doubly blurred
        maxiter=iters,
        subproblem_solver=sps,
        itstat_options={"display": bool(display), "period": 5},
    )
    return solver, sparsity


# --------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default="/home/alex/noir_ml/global/ml-decon/"
                                     "checkpoints_cond_diffusion_npy/best.pt")
    p.add_argument("--data-dir", type=Path,
                   default=Path("/home/alex/noir_ml/global/ml-decon/data/m31bK50"))
    p.add_argument("--split", choices=["val", "train"], default="val")
    p.add_argument("--indices", default="0:16")
    p.add_argument("--psf-file", default="psf_50_true.fits")
    p.add_argument("--psf-sigma", type=float, default=None)
    p.add_argument("--conv-mode", choices=["same", "circular"], default="same",
                   help="'circular' matches the FFT/OTF convention of the RED "
                        "script; 'same' is the honest boundary treatment for "
                        "patches cut out of a larger field.")

    p.add_argument("--iters", type=int, default=60,
                   help="ADMM outer iterations. Far fewer than RED needs "
                        "because the x-update is exact, but each one costs "
                        "--denoise-steps model calls. 30 is measurably "
                        "iteration-limited (+4.8pp completeness going to 60); "
                        "100 is indistinguishable from 60, so 60 is the knee.")
    p.add_argument("--denoise-steps", type=int, default=8,
                   help="reverse-chain steps in the z-update. 1 reproduces the "
                        "one-step RED behaviour (and its 0.24 sharpening "
                        "ceiling); 8-20 is the useful range.")
    p.add_argument("--rho", type=float, default=10.0,
                   help="ADMM penalty. Large rho = trust the prior/split, "
                        "small rho = trust the data solve. This is the "
                        "dominant knob and it TRADES OFF the metrics rather "
                        "than improving them together: at matched sigma over 8 "
                        "patches, rho 0.1 gives the best forced-aperture flux "
                        "(0.999) and rho 10 the best sharpness (conc 0.748 vs "
                        "0.710) and the fewest spurious detections. 10 is the "
                        "default because --l1 plus --renoise recover the flux "
                        "on that branch, which is not true at rho 0.1 (L1 "
                        "there COSTS 8pp of completeness).")
    p.add_argument("--rho-scale", type=float, default=1.0,
                   help="multiply rho by this each outer iteration "
                        "(continuation; >1 tightens the split over the run). "
                        "Keep at 1.0: measured 73.4/73.3/73.2/70.1%% "
                        "completeness at 1.0/1.05/1.15/1.30. It is a crutch "
                        "for running too few iterations and costs accuracy "
                        "once --iters is adequate. Prefer --lam-scale if what "
                        "you want is a decaying schedule.")
    p.add_argument("--lam-scale", type=float, default=1.0,
                   help="multiply lam by this each outer iteration, at FIXED "
                        "rho. sigma = sqrt(lam/rho), so <1 walks the matched "
                        "timestep down over the run: the prior denoises hard "
                        "early and gently late, which is what a diffusion "
                        "sampler does and what a decaying step size is meant "
                        "to achieve. This is DIFFERENT from --rho-scale, which "
                        "lowers sigma and stiffens the split at the same time "
                        "and so cannot tell the two effects apart. 1.0 = off "
                        "(sigma constant, matched t identical every "
                        "iteration -- see the 't 29->29' in the logs).")
    p.add_argument("--lam", type=float, default=1e-3,
                   help="prior weight. Enters ONLY through the denoising level "
                        "sigma = sqrt(lam/rho) IN FLUX UNITS, which is then "
                        "divided by the ideal_norm scale before the timestep "
                        "lookup. With --norm-scale-mode local the scale is "
                        "~0.14, so lam is ~50x SMALLER than the same timestep "
                        "would need under the 'unit' convention -- do not "
                        "carry lam over from admm_diffusion_deconvolve.")
    p.add_argument("--t-max", type=int, default=75,
                   help="cap on the matched timestep; keep <= the "
                        "checkpoint's identity_t_max")
    p.add_argument("--t-min", type=int, default=1,
                   help="FLOOR on the matched timestep. With --rho-scale > 1 "
                        "the matched t decays to 1, where the chain is a "
                        "near-identity and the prior stops acting.")
    p.add_argument("--eta", type=float, default=0.0,
                   help="DDIM stochasticity, MUST be in [0, 1]. 0 = fully "
                        "deterministic (measured best for photometry: flux "
                        "0.995 vs 0.972 at eta=1), 1 = full ancestral.")
    p.add_argument("--eta-end", type=float, default=None,
                   help="anneal eta linearly from --eta to this over the outer "
                        "iterations (also must be in [0,1]). Default: constant.")
    p.add_argument("--avg-last", type=int, default=0,
                   help="average the final K z-iterates into the OUTPUT "
                        "(Polyak averaging). The z-update is a stochastic, "
                        "non-contractive operator, so the iteration samples a "
                        "neighbourhood rather than converging to a fixed point. "
                        "0 = off (use the final iterate).")
    p.add_argument("--output", choices=["x", "z"], default="z",
                   help="which ADMM variable to return. 'z' is the block "
                        "iterate, i.e. the last thing that came out of a prox, "
                        "so it ACTUALLY SATISFIES the constraints -- with "
                        "--nonneg and --l1 it is nonnegative and sparse by "
                        "construction. 'x' is the data-fidelity CG iterate and "
                        "is NOT constrained: the split residual never vanishes "
                        "here, so x carries 4.3%% negative pixels reaching "
                        "-13.7 background sigma, which show up as dark boxes "
                        "around bright sources and quietly corrupt floor_frac "
                        "(that metric counts pixels <= 0, and for x nearly all "
                        "of them are negative rather than at the floor). z is "
                        "also better or tied on every catalogue metric: flux "
                        "0.962 vs 0.956, scatter 0.107 vs 0.117, stars within "
                        "10%% 64.5 vs 60.4. Note x and z DO coincide when "
                        "--l1 0, so a comparison made there does not "
                        "generalize.")
    p.add_argument("--renoise", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="proper forward diffusion at the chain entry, "
                        "x_t = sqrt(abar)*z + sqrt(1-abar)*eps, instead of the "
                        "deterministic rescale. ON BY DEFAULT: it is the "
                        "single best-measured switch in this script and it "
                        "improves every metric at once. At rho 0.1 / 30 iters "
                        "over 8 patches it moves completeness 74.0 -> 77.1%%, "
                        "per-star scatter 0.179 -> 0.134, stars within 10%% "
                        "49.5 -> 59.5%%, concentration 0.710 -> 0.754, and "
                        "floor_frac 1.25 -> 7.28%% against the truth's 7.37 -- "
                        "i.e. it is what makes the recovered background "
                        "statistically correct rather than merely close. "
                        "Reason: by the time ADMM has taken a few steps the "
                        "iterate is far CLEANER than sigma(t0) implies, and an "
                        "input that clean is out-of-distribution in exactly "
                        "the direction that makes the model do nothing.")
    p.add_argument("--clamp-lo", type=float, default=0.0)
    p.add_argument("--clamp-hi", type=float, default=1.0,
                   help="clamp on the chain's x0 estimate in NORMALIZED units. "
                        "The training data is exactly [0, 1] and the asinh "
                        "inverse is explosive past it: for m31bK50 z=1.0 is "
                        "flux 1780 but z=1.2 is 2.5e4 and z=2 overflows "
                        "float32. A 50.0 ceiling (the old default) is not a "
                        "guard at all -- one overshooting pixel then carries "
                        "more flux than the whole patch.")
    p.add_argument("--norm-scale-mode", choices=["local", "secant", "unit"],
                   default="local",
                   help="how sigma is converted from flux to the normalized "
                        "domain the schedule is calibrated in. 'local' = slope "
                        "at the background level (correct). 'secant' = the old "
                        "inverse(1)-inverse(0), which is 1.3e4x too large and "
                        "pins t at t_min. 'unit' = no conversion, reproducing "
                        "admm_diffusion_deconvolve's convention.")
    p.add_argument("--guidance", type=float, default=1.0)
    p.add_argument("--nonneg", action=argparse.BooleanOptionalAction, default=True,
                   help="nonnegativity in the second ADMM block")
    p.add_argument("--l1", type=float, default=0.5,
                   help="FINAL L1 weight for the second block, in units of the "
                        "per-patch background MAD (see --l1-units). 0.5 is "
                        "tuned: on the rho=10 branch it is worth +4.8pp "
                        "completeness over l1=0, and 1.0 buys a further 1pp of "
                        "completeness only by over-shrinking (flux 0.931 vs "
                        "0.955, and 55%% vs 61%% of stars within 10%%). Raising "
                        "it further trades photometry away fast -- at rho 3, "
                        "l1=2.0 reaches 80.9%% completeness with flux 0.685. "
                        "0 = off, and "
                        "the block stays a pure nonnegativity projection. The "
                        "weight is ramped from 0 to this over the run, so the "
                        "block continuously becomes an L1 regularizer rather "
                        "than being swapped in.")
    p.add_argument("--l1-units", choices=["mad", "flux"], default="mad",
                   help="'mad' interprets --l1 as a multiple of the per-patch "
                        "background MAD of the blurred data (recommended: the "
                        "threshold then tracks the actual noise floor). 'flux' "
                        "takes it as an absolute flux-unit weight.")
    p.add_argument("--debias", type=int, default=0, metavar="ITERS",
                   help="after the ADMM run, refit amplitudes on the support "
                        "by projected-gradient NNLS with the L1 term dropped "
                        "(0 = off, 200 is plenty). Only meaningful with --l1 > "
                        "0: soft thresholding biases every amplitude down by "
                        "roughly the threshold, so the sparse configs win "
                        "completeness and concentration while losing 20-30%% of "
                        "each source's flux. Debiasing keeps the support and "
                        "gives the flux back.")
    p.add_argument("--debias-thresh", type=float, default=0.0,
                   help="absolute support cut for --debias; pixels at or below "
                        "it are held at zero during the refit.")
    p.add_argument("--debias-mad", type=float, default=0.0,
                   help="support cut for --debias in robust background sigmas "
                        "of the reconstruction. Prefer this to an absolute "
                        "cut. A LOOSE support (0) makes the refit an "
                        "unregularized deconvolution and costs more "
                        "completeness and sharpness than the flux it buys.")
    p.add_argument("--l1-ramp", type=float, default=0.7,
                   help="fraction of the run over which the weight ramps up. "
                        "The remainder is held at the final value so the tail "
                        "of the iteration sees a fixed problem.")
    p.add_argument("--l1-domain", choices=["flux", "grad"], default="flux",
                   help="'flux' = sparsity of the image itself, fused with the "
                        "nonnegativity prox (point sources on a dark floor). "
                        "'grad' = L1 of the finite difference, i.e. anisotropic "
                        "TV, via a non-identity C -- use this if the diffuse "
                        "background matters, because flux-domain L1 shrinks it "
                        "toward zero along with the noise.")
    p.add_argument("--weights", choices=["ema", "raw"], default="ema")
    p.add_argument("--subproblem", choices=["cg", "circulant"], default="cg",
                   help="x-update solver. 'circulant' is an EXACT direct "
                        "Fourier solve (what the hand-rolled FFT ADMM does) "
                        "and needs --conv-mode circular; 'cg' is a truncated "
                        "conjugate gradient and works with either conv mode.")
    p.add_argument("--cg-tol", type=float, default=1e-3)
    p.add_argument("--cg-maxiter", type=int, default=100)
    p.add_argument("--check-linearity", action="store_true", default=True,
                   help="probe ideal_norm for nonlinearity and warn if a single "
                        "scalar sigma is not well defined")
    p.add_argument("--no-fits", dest="write_fits", action="store_false",
                   help="skip writing <out-dir>/fits/{recon,truth}/*.fits")
    p.add_argument("--n-show", type=int, default=4,
                   help="rows in compare.png, one per patch. 0 or negative = "
                        "ALL the patches in --indices.")
    p.add_argument("--stretch", choices=["asinh", "linear"], default="asinh",
                   help="display stretch for compare.png. asinh is scaled to "
                        "each patch's own sigma-clipped background, which is "
                        "the only way the faint end is visible; linear is the "
                        "old 1-99.5%% percentile clip.")
    p.add_argument("--crop", type=int, default=4)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=Path, default=Path("admm_diff_out"))
    args = p.parse_args()

    for nm, v in (("--eta", args.eta), ("--eta-end", args.eta_end)):
        if v is not None and not (0.0 <= v <= 1.0):
            p.error(f"{nm}={v} is outside [0, 1]. DDIM's eta is a fraction of "
                    f"the ancestral noise, not a gain. At {nm}>1 the term "
                    f"1 - abar_next - s^2 goes negative and clamps to 0, which "
                    f"deletes the deterministic direction from EVERY chain "
                    f"step. Use 0.0 (best measured) to 1.0.")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    gen = torch.Generator(device=device).manual_seed(args.seed)

    model, T, ck = load_checkpoint(args.ckpt, device, weights=args.weights)
    alpha_bar = cosine_alpha_bar(T).to(device)
    norms = ck["dataset_norm"] or json.loads(
        (args.data_dir / "norm.json").read_text())
    obs_norm = TorchNorm(norms["observed"])
    ideal_norm = TorchNorm(norms["ideal"])
    has_null = float(ck.get("p_uncond") or 0.0) > 0.0

    # --- domain bookkeeping -------------------------------------------------
    # observed_np is in the obs_norm NORMALIZED domain (that is how it was
    # stored). Two different things are derived from it and they must not be
    # confused:
    #   y_cond : normalized, torch  -> conditioning input to the model
    #   b      : flux, jax          -> the ADMM measurement
    observed_np = np.load(args.data_dir / f"{args.split}_observed.npy")
    ideal_np = np.load(args.data_dir / f"{args.split}_ideal.npy")
    idx = parse_indices(args.indices, len(observed_np))

    y_cond_all = torch.from_numpy(observed_np[idx]).double().to(device)
    b_all = obs_norm.inverse(y_cond_all)                       # flux
    truth_all = ideal_norm.inverse(
        torch.from_numpy(ideal_np[idx]).float().to(device))    # flux

    norm_scale, z_ref, nonlin = norm_scale_for(
        ideal_norm, b_all, args.norm_scale_mode, device)
    if args.check_linearity and nonlin > 1e-2:
        print(f"[warn] ideal_norm is nonlinear: the slope grows {nonlin:.3g}x "
              f"between the background (z={z_ref:.3f}) and z+0.3. A single "
              f"scalar sigma is therefore only an approximation, calibrated at "
              f"the background -- bright sources see effectively LESS "
              f"regularization than the sky does.")

    # Sanity anchor: the noise level actually present in the data, expressed in
    # the units the timestep lookup wants. A useful sigma is near this, and any
    # lam/rho that lands orders of magnitude below it means the chain is being
    # asked to denoise nothing (t pins at t_min and acts as the identity).
    b_mad_all = 1.4826 * float(np.median(np.abs(
        b_all.cpu().numpy() - np.median(b_all.cpu().numpy()))))
    sig_data_z = b_mad_all / max(norm_scale, 1e-12)
    t_data = t_for_sigma(sigma_of_t(alpha_bar), sig_data_z, T - 1, 0)

    if args.psf_file:
        psf = load_kernel(args.psf_file)
    else:
        psf = gaussian_kernel(args.psf_sigma)
    psf = np.asarray(psf, dtype=np.float64)
    psf = psf / psf.sum()
    psf_j = snp.array(psf)

    B, _, H, W = b_all.shape
    print(f"[data] {args.split}: {len(idx)} patches of {H}x{W}")
    print(f"[psf]  {'gaussian %.2f' % args.psf_sigma if args.psf_sigma else args.psf_file}")
    print(f"[norm] mode={args.norm_scale_mode}  flux per normalized unit = "
          f"{norm_scale:.4g} at z_bg={z_ref:.4f}")
    sig0 = float(np.sqrt(args.lam / args.rho)) / max(norm_scale, 1e-12)
    print(f"[sched] data MAD {b_mad_all:.4g} flux -> sigma_z {sig_data_z:.4g} "
          f"(t~{t_data}).  lam/rho give sigma_z {sig0:.4g} -> t0 "
          f"{t_for_sigma(sigma_of_t(alpha_bar), sig0, args.t_max, args.t_min)}")
    print(f"[admm] iters={args.iters} steps={args.denoise_steps} rho={args.rho} "
          f"lam={args.lam} t_max={args.t_max} nonneg={args.nonneg}")
    print(f"Solving on {device_info()}\n")

    # SCICO's Convolve is not batch-aware with a 2-D kernel, and the ADMM
    # residuals/continuation are per-image quantities anyway, so solve each
    # patch independently.
    recons, psnrs = [], []
    for k in range(B):
        b = snp.array(b_all[k, 0].cpu().numpy())
        truth = truth_all[k, 0].cpu().numpy()

        if args.conv_mode == "circular":
            A = linop.CircularConvolve(h=psf_j, input_shape=(H, W))
        else:
            A = linop.Convolve(h=psf_j, input_shape=(H, W), mode="same")

        prior = CondDenoise(
            model, alpha_bar, ideal_norm,
            y_cond=y_cond_all[k:k + 1],
            generator=gen,
            lam=args.lam,
            n_steps=args.denoise_steps,
            guidance=args.guidance,
            t_min=args.t_min,
            t_max=args.t_max,
            has_null=has_null,
            eta=args.eta,
            renoise=args.renoise,
            clamp=(args.clamp_lo, args.clamp_hi),
            norm_scale=norm_scale,
            device=device,
        )

        # Robust background scale of this patch, used to put --l1 on a
        # noise-relative footing instead of an arbitrary absolute one.
        b_np_k = np.asarray(b)
        mad = 1.4826 * float(np.median(np.abs(b_np_k - np.median(b_np_k))))
        w_final = args.l1 * (mad if args.l1_units == "mad" else 1.0)

        solver, sparsity = build_solver(
            b, A, prior, args.rho, args.iters, args.nonneg,
            args.cg_tol, args.cg_maxiter,
            l1_weight=w_final, l1_domain=args.l1_domain,
            subproblem=args.subproblem)
        print(f"[patch {k}]  mad {mad:.4g}  l1_final {w_final:.4g}")
        x, _ = run(solver, prior, args.iters, rho_scale=args.rho_scale,
                   lam_scale=args.lam_scale,
                   eta_end=args.eta_end, avg_last=args.avg_last,
                   log_every=args.log_every, sparsity=sparsity,
                   l1_final=w_final, l1_ramp=args.l1_ramp,
                   output=args.output)

        if args.debias > 0:
            x = debias(x, b, A, iters=args.debias, thresh=args.debias_thresh,
                       thresh_mad=args.debias_mad, nonneg=args.nonneg)

        # NO clip to [0, 1]: x is in flux units. Nonnegativity, if wanted, is
        # already enforced by the indicator block above.
        x_np = np.asarray(x)
        recons.append(x_np)

        c = args.crop
        xa, ta = (x_np[c:-c, c:-c], truth[c:-c, c:-c]) if c else (x_np, truth)
        psnrs.append(float(metric.psnr(snp.array(ta), snp.array(xa))))
        print(f"[patch {k}] psnr {psnrs[-1]:.2f} dB")

    recons = np.stack(recons)
    truth_np = truth_all.cpu().numpy()[:, 0]
    b_np = b_all.cpu().numpy()[:, 0]
    print(f"\n[done] mean psnr {np.mean(psnrs):.2f} dB over {B} patches")

    try:
        peaks = find_peaks(truth_np)
        print(f"[phot] concentration truth {concentration(truth_np, peaks):.4f}  "
              f"recon {concentration(recons, peaks):.4f}  "
              f"blurred {concentration(b_np, peaks):.4f}")
    except Exception as exc:  # signature differs across revisions of cond_sample_npy
        print(f"[phot] skipped ({exc})")

    np.save(args.out_dir / "recon.npy", recons)
    if args.write_fits:
        try:
            from astropy.io import fits
            for sub, arr in (("recon", recons), ("truth", truth_np)):
                d = args.out_dir / "fits" / sub
                d.mkdir(parents=True, exist_ok=True)
                for k in range(B):
                    fits.PrimaryHDU(arr[k].astype(np.float32)).writeto(
                        d / f"{k:04d}.fits", overwrite=True)
        except ImportError:
            print("[fits] astropy not available, skipping")

    n_show = B if args.n_show <= 0 else min(B, args.n_show)
    fig, ax = plt.subplots(nrows=n_show, ncols=3,
                           figsize=(10.5, 3.6 * n_show), squeeze=False)
    for k in range(n_show):
        # Asinh, scaled to each patch's own background sigma. A linear
        # percentile stretch is useless here: the truth's median is ~0.008 and
        # its max ~520, so 1-99.5% clips every source to one saturated colour
        # and the interesting faint end to black.
        if args.stretch == "asinh":
            lw = max(sig_std(truth_np[k]), 1e-30)
            nrm = AsinhNorm(linear_width=lw, vmin=float(truth_np[k].min()),
                            vmax=float(truth_np[k].max()))
            kw = {"norm": nrm}
        else:
            vmin, vmax = np.percentile(truth_np[k], [1, 99.5])
            kw = {"vmin": vmin, "vmax": vmax}
        for j, (img, ttl) in enumerate((
                (truth_np[k], "Ground truth"),
                (b_np[k], "Blurred, noisy"),
                (recons[k], f"Deconvolved: {psnrs[k]:.2f} dB"))):
            ax[k][j].imshow(img, origin="lower", cmap="magma", **kw)
            ax[k][j].set_title(ttl, fontsize=9)
            ax[k][j].axis("off")
        ax[k][0].text(-0.04, 0.5, f"patch {idx[k]}", rotation=90,
                      transform=ax[k][0].transAxes, va="center", ha="center",
                      fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out_dir / "compare.png", dpi=130)
    print(f"[out]  {args.out_dir}  (compare.png: {n_show} of {B} patches)")


if __name__ == "__main__":
    main()