"""
poisson_pnp_deconvolve.py

P4IP-style deconvolution (Rond, Giryes & Elad 2015, arXiv:1511.02500):
Plug-and-Play ADMM with the POISSON log-likelihood as the data term,
using the same asinh-space diffusion prior as pnp_deconvolve.py.

ADMM iteration (P4IP Algorithm 1, deblurring variant):

    x-step:  x^{k+1} = argmin_{x>=0}  PoissonNLL(y | Cx)
                                      + (lam/2)||x - (v^k - u^k)||^2
             (no closed form when C is a blur; solved by MONOTONE
              projected gradient descent with a backtracking line search:
              every accepted inner step is guaranteed not to increase the
              subproblem objective, and the achieved decrease is logged)
    v-step:  v^{k+1} = GaussianDenoise(x^{k+1} + u^k), sigma^2 = beta/lam
             (AsinhProx -- the diffusion prior, unchanged; P4IP's whole
              point is that the denoiser is a black box)
    u-step:  u^{k+1} = u^k + x^{k+1} - v^{k+1}
    lam <- lam * lam_step      (increasing lam anneals the denoiser)

WHAT CHANGED vs. the previous version, and why
----------------------------------------------
1) The data term is a faithful PyTorch port of scico.loss.PoissonLoss:

       L(x) = scale * sum_i m_i [ (Cx)_i - y_i log((Cx)_i + eps)
                                  + lgamma(y_i + 1) ]

   with m an optional border mask (see 4). The lgamma(y+1) = log(y!)
   term is constant in x; SCICO keeps it (their `.const`) and so do we,
   for two reasons: L is then a true negative log-likelihood, and
   keeping it PER PIXEL cancels the O(+-1e3) magnitudes of the other
   two terms, leaving O(1)-O(10) summands, so float32 cancellation
   cannot corrupt the line-search comparisons (reductions additionally
   accumulate in float64). SCICO's default scale is 0.5; the driver
   passes scale=1.0 so lam/beta keep their P4IP meaning.

2) eps (--eps, default 1e-5) sits INSIDE the log, so the gradient ratio
   y/(Cx+eps) stays finite as (Cx)_i -> 0. This is the beta-regularised
   likelihood of Klatzer et al. 2026 (arXiv:2503.16222, Eq. 8): beta is
   "a constant background noise level" that makes grad log p(y|x)
   Lipschitz on the positive orthant, with constant ~ max(y)/beta^2.
   A tiny eps therefore means huge curvature next to zero-flux pixels;
   the backtracking absorbs it, but if the x-step burns many halvings,
   raise --eps (the paper's practical recipe for its Euclidean samplers
   is beta = 1% of the mean intensity of y, their Sec. 4.3).

3) Nonnegativity by PROJECTION AFTER EVERY UPDATE (the projected scheme
   of the same paper, Eq. 10): each inner trial point is
   clamp(x - t*grad, min=0), and the v-step output is clamped >= 0.
   The observed y is still VALIDATED, never silently clipped, on load.

4) The data term is summed only over pixels whose PSF support lies
   fully inside the frame (border mask = kernel half-width): zero-padded
   forward convolution systematically underestimates Cx at the frame
   edge -- the same edge-leakage guard as the L2 pipeline. Disable with
   --no-border-mask.

5) Convergence bookkeeping. IMPORTANT: in P4IP the Poisson NLL of x is
   EXPECTED TO RISE as lam ramps -- the quadratic term drags x ever
   closer to the denoised v - u, trading data fit for prior consistency
   -- while the NLL of v falls; at convergence the two curves pinch
   together and the primal residual ||x - v||/||v|| -> 0. Watching
   NLL(x) alone therefore reads as "the error is increasing" even when
   the algorithm is working. The history and the output figure now track
   BOTH NLLs, offset by the saturated floor min_mu NLL(mu) (attained at
   mu = y), plus the residual. The printed reduced deviance
   2*(NLL - NLL_sat)/npix is the chi^2_red analogue for count data:
   ~1 means the fit is good to shot noise; >>1 underfitting or forward-
   model mismatch; <<1 means --peak is set too low (fitting noise).

NOTES (unchanged):
  - The Poisson likelihood requires y >= 0. This dataset was verified to
    be nonnegative upstream (hard zero floor), so no clipping of y is
    performed; the script VALIDATES nonnegativity and stops if negatives
    appear (e.g. if the patch pipeline changes), rather than silently
    distorting the noise statistics.
  - Flux is rescaled to pseudo-counts (y_counts = y * scale, with scale
    set so the brightest pixel ~ --peak). The Poisson model is a counts
    model; its noise level is meaningless in arbitrary flux units.
    Reconstruction is scaled back to flux units on output.

Usage:
  python poisson_pnp_deconvolve.py \
      --ckpt flat_cnn_stars.pt --transform-json flat_cnn_stars_transform.json \
      --input patches/blurry/fits/grid_00002_original.fits \
      --psf-sigma 2.2 --peak 1000 --outer 20 --out-dir p4ip_out
"""

import argparse
import os

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from astro_transforms import AsinhTransform
from flat_cnn_diffusion import FlatCNN, Schedule, AsinhProx, get_device
from pnp_deconvolve import PSFOperator, gaussian_kernel, load_model, show


def sigma_clipped_std(a, iters=5, k=3.0):
    a = np.asarray(a, dtype=np.float64).ravel().copy()
    for _ in range(iters):
        med, std = np.median(a), np.std(a)
        keep = np.abs(a - med) < k * std
        if keep.sum() == 0:
            return float(std)
        a = a[keep]
    return float(np.std(a))


def norm01(a):
    lo, hi = a.min(), a.max()
    return (a - lo) / max(hi - lo, 1e-30)


class PoissonLoss:
    """PyTorch port of scico.loss.PoissonLoss (SCICO 0.0.7).

        L(x) = scale * sum_i m_i [ (Ax)_i - y_i log((Ax)_i + eps)
                                   + lgamma(y_i + 1) ]

    Differences from SCICO, all deliberate:
      * eps > 0 inside the log. SCICO evaluates log(Ax) directly and
        returns -inf/nan when (Ax)_i <= 0; eps is the beta-smoothing of
        Klatzer et al. 2026 (arXiv:2503.16222, Eq. 8), which keeps the
        loss and its gradient,

            grad L(x) = scale * A^T[ m * (1 - y / (Ax + eps)) ],

        finite on the whole nonnegative orthant ("a constant background
        noise level", their footnote 1).
      * optional pixel mask m (border guard for zero-padded convolution).
      * Ax is clamped at 0 before the log: a measured PSF with small
        negative wings can push Ax slightly negative even for x >= 0.
      * reductions accumulate in float64.

    The lgamma(y+1) = log(y!) term is constant in x. SCICO keeps it
    (their `.const` attribute) so the value is a true negative
    log-likelihood; we additionally keep it PER PIXEL inside the sum,
    which cancels the O(+-1e3) magnitudes of the other two terms
    pixel-by-pixel and leaves O(1)-O(10) summands -- float32
    cancellation then cannot corrupt the line-search comparisons in
    x_step.
    """

    def __init__(self, y, A=None, scale=0.5, eps=1e-5, mask=None):
        self.y = y
        self.A = A if A is not None else (lambda x: x)
        self.scale = float(scale)
        self.eps = float(eps)
        self.mask = torch.ones_like(y) if mask is None else mask.to(y.dtype)
        self.lgamma_y1 = torch.lgamma(y + 1.0)   # scico's .const, per pixel
        self.npix = float(self.mask.sum())

    def value_from_Ax(self, Ax):
        """Loss from a precomputed forward projection Ax (lets the line
        search pay one convolution per trial point, nothing more)."""
        Ax = Ax.clamp(min=0)
        per_pixel = Ax - self.y * torch.log(Ax + self.eps) + self.lgamma_y1
        return self.scale * (self.mask * per_pixel).sum(dtype=torch.float64)

    def __call__(self, x):
        return self.value_from_Ax(self.A(x))

    def saturated(self):
        """Floor min_{mu>=0} of the pointwise NLL (attained at mu ~ y):
        the best value ANY model could reach. 2*(L - floor)/npix is then
        the reduced Poisson deviance, the chi^2_red analogue for counts."""
        with torch.no_grad():
            mu = (self.y - self.eps).clamp(min=0)
            return float(self.value_from_Ax(mu))


def poisson_nll(x, y, op, eps):
    """Back-compat wrapper for older callers (e.g. compare_l2_poisson.py):
    unmasked, scale=1 Poisson NLL of x under the forward model op.C.

    Unlike the old torch.nn.functional.poisson_nll_loss call this now
    includes the constant sum(lgamma(y+1)) term -- a pure shift, gradient
    unchanged. Prefer building one PoissonLoss and reusing it."""
    return PoissonLoss(y, A=op.C, scale=1.0, eps=eps)(x)


def x_step(loss, lam, target, x_init, n_inner=60, rtol=1e-6,
           t_init=1.0, max_backtracks=40):
    """Inner solve of the ADMM x-subproblem by MONOTONE projected
    gradient descent with a backtracking (Armijo-type) line search:

        minimize_{x >= 0}   F(x) = loss(x) + (lam/2)||x - target||^2

    Trial point:  x+ = clamp(x - t * grad F(x), min=0)
    (the projection = the nonnegativity cut applied after EVERY update,
    cf. the projected scheme, Eq. 10 of arXiv:2503.16222).

    Accept iff the sufficient-decrease condition holds:

        F(x+) <= F(x) + <g, x+ - x> + (1/2t) ||x+ - x||^2 .

    Projection optimality makes the bracketed model term <= 0, so every
    accepted step is non-increasing: the subproblem objective CANNOT go
    up. (The previous Adam-with-post-hoc-clamp loop had no such
    guarantee, kept momentum state inconsistent with the clamp, always
    ran a fixed 60 iterations, and reported nothing about whether it had
    actually decreased anything.)

    The gradient comes from autograd through `loss`, i.e. it is exactly
    C^T(1 - y/(Cx+eps)) + lam*(x - target); no adjoint API is needed
    from PSFOperator. Backtracking self-tunes the step size, so no
    Lipschitz constant is required either (the theoretical one,
    ~ max(y)/eps^2 per the paper's Sec. 4.2.1, would be uselessly
    conservative -- as the paper itself observes for its own bounds).

    Returns (x, info); info records the achieved decrease so the outer
    loop can verify each subproblem really went downhill.
    """
    target = target.detach()

    def F(z):
        with torch.no_grad():
            return (float(loss(z))
                    + 0.5 * lam * float((z - target).pow(2)
                                        .sum(dtype=torch.float64)))

    x = x_init.detach().clone().clamp_(min=0)
    t = float(t_init)
    F_x = F(x)
    info = {"F0": F_x, "F1": F_x, "iters": 0, "step": t, "backtracks": 0}

    for _ in range(n_inner):
        xg = x.clone().requires_grad_(True)
        F_graph = (loss(xg)
                   + 0.5 * lam * (xg - target).pow(2)
                                              .sum(dtype=torch.float64))
        (g,) = torch.autograd.grad(F_graph, xg)

        accepted = False
        for _bt in range(max_backtracks):
            x_new = (x - t * g).clamp(min=0)   # projection, every update
            dx = x_new - x
            model = (float((g * dx).sum(dtype=torch.float64))
                     + 0.5 / t * float(dx.pow(2).sum(dtype=torch.float64)))
            F_new = F(x_new)
            if F_new <= F_x + model:
                accepted = True
                break
            t *= 0.5
            info["backtracks"] += 1
        if not accepted:
            break            # numerically stationary at this precision

        x, F_prev, F_x = x_new, F_x, F_new
        info["iters"] += 1
        if F_prev - F_x <= rtol * (abs(F_x) + 1.0):
            break            # relative progress below tolerance
        t *= 1.5             # optimistic growth; backtracking trims it

    info["F1"] = F_x
    info["step"] = t
    return x, info


def p4ip(y_counts, op, prox: AsinhProx, counts_scale: float,
         n_outer=20, n_inner=60, beta=1.0, lam0=None, lam_step=1.3,
         eps=1e-5, verbose=True, border_mask=None, rtol=1e-6):
    """Run P4IP ADMM. y_counts: (1,1,H,W), nonnegative pseudo-counts.

    counts_scale converts flux -> counts; the diffusion prior operates in
    flux units, so the v-step converts down and back up around AsinhProx.

    Returns (v, history). history[k] keys:
      poisson_nll      NLL of x after the x-step. Kept under the old key
                       name, but note: this is EXPECTED to rise as lam
                       ramps (see module docstring, point 5).
      poisson_nll_v    NLL of the denoised iterate v -- the actual
                       estimate; this is the curve that should fall.
      primal_residual  ||x - v|| / ||v||  (should -> 0; the standard ADMM
                       convergence monitor, cf. Boyd et al. 2011)
      x_step_F0/F1     inner objective before/after (F1 <= F0 always)
      inner_iters, sigma_counts, lam, nll_sat, npix
    """
    device = y_counts.device
    loss = PoissonLoss(y_counts, A=op.C, scale=1.0, eps=eps,
                       mask=border_mask)
    nll_sat = loss.saturated()

    if lam0 is None:
        # sigma0 = sqrt(beta/lam0) ~ sqrt(peak): start the denoiser at
        # roughly the photon-noise level of the brightest pixels
        peak = float(y_counts.max())
        lam0 = beta / max(peak, 1.0)
    lam = float(lam0)

    x = y_counts.clone()          # init at the observation (P4IP sec 3.1.1)
    v = x.clone()
    u = torch.zeros_like(x)
    t_ws = 1.0                    # warm-started inner step size
    history = []

    if verbose:
        nll0 = float(loss(x))
        print(f"  saturated NLL floor = {nll_sat:.6e}   "
              f"scored pixels = {int(loss.npix)}")
        print(f"  NLL at init (x = y) = {nll0:.6e}   "
              f"[reduced deviance = "
              f"{2.0 * (nll0 - nll_sat) / loss.npix:.3f}]")

    for k in range(n_outer):
        # ---- x-step: Poisson likelihood + quadratic pull toward v - u ----
        x, info = x_step(loss, lam, (v - u), x_init=x,
                         n_inner=n_inner, rtol=rtol, t_init=t_ws)
        t_ws = info["step"]

        # ---- v-step: black-box Gaussian denoiser = diffusion prior -------
        sigma_counts = float(np.sqrt(beta / lam))
        xu_flux = (x + u) / counts_scale
        v = prox(xu_flux, sigma_flux=sigma_counts / counts_scale) * counts_scale
        v = v.clamp(min=0)        # projection onto the nonneg orthant (Pi_C)

        # ---- u-step ------------------------------------------------------
        u = u + x - v

        with torch.no_grad():
            nll_x = float(loss(x))
            nll_v = float(loss(v))
            num = (x - v).pow(2).sum(dtype=torch.float64).sqrt()
            den = v.pow(2).sum(dtype=torch.float64).sqrt().clamp(min=1e-30)
            res = float(num / den)

        history.append({"iter": k, "poisson_nll": nll_x,
                        "poisson_nll_v": nll_v, "primal_residual": res,
                        "sigma_counts": sigma_counts, "lam": lam,
                        "inner_iters": info["iters"],
                        "x_step_F0": info["F0"], "x_step_F1": info["F1"],
                        "nll_sat": nll_sat, "npix": loss.npix})
        if verbose:
            print(f"  outer {k+1:3d}/{n_outer}  NLL(x) = {nll_x:.6e}  "
                  f"NLL(v) = {nll_v:.6e}  ||x-v||/||v|| = {res:.3e}  "
                  f"sigma = {sigma_counts:7.3f} counts  lam = {lam:.3e}  "
                  f"inner = {info['iters']:2d}  "
                  f"F: {info['F0']:.6e} -> {info['F1']:.6e}")
        lam *= lam_step

    return v, history   # v is the denoised iterate; return it as the estimate


def forward_check(y_flux: np.ndarray, truth_flux: np.ndarray,
                  op: PSFOperator, device, out_png: str):
    """Pair-verification: does PSF * truth actually reproduce y?

    Plots truth | C(truth) | y | residual, and prints flux ratio, relative
    residual, and any registration shift (peak of the cross-correlation).
    If the pairs and the assumed PSF are right, C(truth) and y should agree
    to the noise level, the flux ratio should be ~1, and the shift (0, 0).
    """
    t = torch.from_numpy(truth_flux.astype(np.float32))[None, None].to(device)
    ct = op.C(t)[0, 0].cpu().numpy()

    flux_ratio = float(y_flux.sum() / max(ct.sum(), 1e-30))
    resid = y_flux - ct
    rel_resid = float(np.linalg.norm(resid) / max(np.linalg.norm(ct), 1e-30))

    # registration check via FFT cross-correlation peak
    F1 = np.fft.fft2(y_flux - y_flux.mean())
    F2 = np.fft.fft2(ct - ct.mean())
    xc = np.fft.fftshift(np.fft.ifft2(F1 * np.conj(F2)).real)
    py, px = np.unravel_index(np.argmax(xc), xc.shape)
    shift = (py - y_flux.shape[0] // 2, px - y_flux.shape[1] // 2)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    show(axes[0], truth_flux, "true sharp x")
    show(axes[1], ct, "C(truth) = PSF * sharp")
    show(axes[2], y_flux, "observed blurry y")
    vmax = np.percentile(np.abs(resid), 99.5)
    axes[3].imshow(resid, origin="lower", cmap="RdBu_r",
                   vmin=-vmax, vmax=vmax)
    axes[3].set_title("residual  y - C(truth)", fontsize=9)
    axes[3].axis("off")
    fig.suptitle(f"Forward-model check: flux(y)/flux(C truth) = "
                 f"{flux_ratio:.3f}   rel. residual = {rel_resid:.3f}   "
                 f"shift = {shift}")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)

    print(f"[forward check] flux(y) / flux(C @ truth) = {flux_ratio:.4f}  "
          f"(should be ~1; ~21 means the flux bug is still in)")
    print(f"[forward check] relative residual ||y - C(truth)|| / ||C(truth)||"
          f" = {rel_resid:.4f}  (noise-level small if pair + PSF are right)")
    print(f"[forward check] registration shift (dy, dx) = {shift}  "
          f"(nonzero means the pair is misaligned)")
    print(f"[forward check] wrote {out_png}")
    return flux_ratio, rel_resid, shift


def reconstruction_check(y_flux: np.ndarray, x_flux: np.ndarray,
                         op: PSFOperator, device, counts_scale: float,
                         out_png: str):
    """Self-consistency check on the RECONSTRUCTION (no truth needed):
    does PSF * x_hat actually reproduce the observed y?

    Plots x_hat | C(x_hat) | y | residual, and prints:
      * flux(x_hat)/flux(y)  -- flux conservation through the
        deconvolution; should be ~1 (up to edge leakage),
      * ||y - C(x_hat)|| / ||y||  next to its SHOT-NOISE EXPECTATION
        sqrt(sum(y_counts)) / ||y_counts||. A good reconstruction lands
        near the expectation; a value near 1 means C(x_hat) explains
        essentially none of the data,
      * the registration shift of C(x_hat) against y.
    """
    t = torch.from_numpy(x_flux.astype(np.float32))[None, None].to(device)
    cx = op.C(t)[0, 0].cpu().numpy()

    flux_ratio = float(x_flux.sum() / max(y_flux.sum(), 1e-30))
    resid = y_flux - cx
    rel_resid = float(np.linalg.norm(resid)
                      / max(np.linalg.norm(y_flux), 1e-30))
    y_counts = y_flux * counts_scale
    rel_shot = float(np.sqrt(max(y_counts.sum(), 0.0))
                     / max(np.linalg.norm(y_counts), 1e-30))

    # registration check via FFT cross-correlation peak
    F1 = np.fft.fft2(y_flux - y_flux.mean())
    F2 = np.fft.fft2(cx - cx.mean())
    xc = np.fft.fftshift(np.fft.ifft2(F1 * np.conj(F2)).real)
    py, px = np.unravel_index(np.argmax(xc), xc.shape)
    shift = (py - y_flux.shape[0] // 2, px - y_flux.shape[1] // 2)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    show(axes[0], x_flux, "reconstruction x_hat")
    show(axes[1], cx, "C(x_hat) = PSF * x_hat")
    show(axes[2], y_flux, "observed blurry y")
    vmax = np.percentile(np.abs(resid), 99.5)
    axes[3].imshow(resid, origin="lower", cmap="RdBu_r",
                   vmin=-vmax, vmax=vmax)
    axes[3].set_title("residual  y - C(x_hat)", fontsize=9)
    axes[3].axis("off")
    fig.suptitle(f"Reconstruction check: flux(x_hat)/flux(y) = "
                 f"{flux_ratio:.3f}   ||y - C(x_hat)||/||y|| = "
                 f"{rel_resid:.3f}  (shot-noise expectation ~ "
                 f"{rel_shot:.3f})   shift = {shift}")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)

    print(f"[recon check] flux(x_hat) / flux(y) = {flux_ratio:.4f}  "
          f"(flux conservation through the deconvolution; should be ~1)")
    print(f"[recon check] ||y - C(x_hat)|| / ||y|| = {rel_resid:.4f}  vs "
          f"shot-noise expectation ~ {rel_shot:.4f}")
    print(f"[recon check]   (~expectation: fit good to the noise level; "
          f"~1: x_hat explains essentially none of the data)")
    print(f"[recon check] registration shift (dy, dx) = {shift}")
    print(f"[recon check] wrote {out_png}")
    return flux_ratio, rel_resid, shift


def recon_check(y_flux: np.ndarray, recon_flux: np.ndarray,
                op: PSFOperator, device, out_png: str):
    """Push the RECONSTRUCTION back through the forward model: does
    C(x_hat) reproduce the observed y?

    This is the spatial version of the NLL(v) convergence curve, which
    scores exactly C(v) against y under the masked Poisson likelihood.
    The flux ratio checks flux conservation through the deconvolution,
    the residual map shows WHERE the model fails (structured residual =
    real misfit; featureless shot-noise residual = converged), and the
    cross-correlation shift catches registration errors. Runs on every
    invocation -- no ground truth needed.
    """
    r = torch.from_numpy(recon_flux.astype(np.float32))[None, None].to(device)
    cr = op.C(r)[0, 0].cpu().numpy()

    flux_ratio = float(y_flux.sum() / max(cr.sum(), 1e-30))
    resid = y_flux - cr
    rel_resid = float(np.linalg.norm(resid) / max(np.linalg.norm(cr), 1e-30))

    # registration check via FFT cross-correlation peak
    F1 = np.fft.fft2(y_flux - y_flux.mean())
    F2 = np.fft.fft2(cr - cr.mean())
    xc = np.fft.fftshift(np.fft.ifft2(F1 * np.conj(F2)).real)
    py, px = np.unravel_index(np.argmax(xc), xc.shape)
    shift = (py - y_flux.shape[0] // 2, px - y_flux.shape[1] // 2)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    show(axes[0], recon_flux, "reconstruction x_hat")
    show(axes[1], cr, "C(x_hat) = PSF * reconstruction")
    show(axes[2], y_flux, "observed blurry y")
    vmax = np.percentile(np.abs(resid), 99.5)
    axes[3].imshow(resid, origin="lower", cmap="RdBu_r",
                   vmin=-vmax, vmax=vmax)
    axes[3].set_title("residual  y - C(x_hat)", fontsize=9)
    axes[3].axis("off")
    fig.suptitle(f"Reconstruction check: flux(y)/flux(C x_hat) = "
                 f"{flux_ratio:.3f}   rel. residual = {rel_resid:.3f}   "
                 f"shift = {shift}")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)

    print(f"[recon check] flux(y) / flux(C @ x_hat) = {flux_ratio:.4f}  "
          f"(!= 1 means the deconvolution did not conserve flux)")
    print(f"[recon check] relative residual ||y - C(x_hat)|| / ||C(x_hat)|| "
          f"= {rel_resid:.4f}  (should approach the noise level at "
          f"convergence)")
    print(f"[recon check] registration shift (dy, dx) = {shift}")
    print(f"[recon check] wrote {out_png}")
    return flux_ratio, rel_resid, shift


def main():
    p = argparse.ArgumentParser(description="P4IP Poisson-likelihood "
                                            "deconvolution with diffusion prior")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--transform-json", required=True)
    p.add_argument("--input", required=True, help="blurry FITS patch")
    p.add_argument("--truth", default=None)
    p.add_argument("--psf-file", default=None)
    p.add_argument("--psf-sigma", type=float, default=None)
    p.add_argument("--peak", type=float, default=1000.0,
                   help="pseudo-count value assigned to the brightest pixel "
                        "of y (sets the Poisson noise regime)")
    p.add_argument("--outer", type=int, default=20)
    p.add_argument("--inner", type=int, default=60,
                   help="MAX inner iterations for the x-step; the projected-"
                        "gradient solver stops early once relative progress "
                        "drops below --rtol")
    p.add_argument("--beta", type=float, default=1.0, help="prior weight")
    p.add_argument("--lam0", type=float, default=None)
    p.add_argument("--lam-step", type=float, default=1.3)
    p.add_argument("--eps", type=float, default=1e-5,
                   help="floor added inside log(Cx + eps); the beta-"
                        "regularised likelihood of arXiv:2503.16222 Eq. 8. "
                        "If the x-step backtracks heavily near zero-flux "
                        "pixels, raise this (the paper's recipe: ~1%% of "
                        "the mean of y_counts).")
    p.add_argument("--rtol", type=float, default=1e-6,
                   help="relative-progress stopping tolerance for the "
                        "inner x-step")
    p.add_argument("--no-border-mask", action="store_true",
                   help="score the Poisson NLL on every pixel, including "
                        "the border ring where zero-padded convolution "
                        "biases Cx low (default: mask kernel half-width)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default="p4ip_out")
    args = p.parse_args()

    if (args.psf_file is None) == (args.psf_sigma is None):
        p.error("provide exactly one of --psf-file / --psf-sigma")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = get_device()
    print(f"Device: {device}")

    model, schedule, transform, cfg = load_model(
        args.ckpt, args.transform_json, device)
    prox = AsinhProx(model, schedule, transform)

    from astropy.io import fits as afits
    y_flux = afits.getdata(args.input).astype(np.float32)

    # ---- nonnegativity validation + count scaling -------------------------
    n_neg = int((y_flux < 0).sum())
    if n_neg > 0:
        raise ValueError(
            f"input has {n_neg} negative pixels (min {y_flux.min():.3e}); "
            "the Poisson likelihood requires y >= 0. This dataset was "
            "expected to be nonnegative -- investigate before proceeding "
            "(use the L2 pipeline for sky-subtracted data with noise).")
    counts_scale = args.peak / max(float(y_flux.max()), 1e-30)
    y_counts = torch.from_numpy(y_flux * counts_scale)[None, None].to(device)
    print(f"Nonnegativity OK (min = {y_flux.min():.3e}); "
          f"counts scale = {counts_scale:.4g} (peak {args.peak})")

    if args.psf_file:
        kernel = afits.getdata(args.psf_file).astype(np.float64)
    else:
        kernel = gaussian_kernel(args.psf_sigma)
    op = PSFOperator(kernel, device)

    # ---- border mask: score only pixels with full PSF support -------------
    border_mask = None
    if not args.no_border_mask:
        kh, kw = kernel.shape
        mh, mw = kh // 2, kw // 2
        H, W = y_flux.shape
        if 2 * mh >= H or 2 * mw >= W:
            print("[warn] kernel wider than the frame; border mask disabled")
        else:
            m = torch.zeros(1, 1, H, W, device=device)
            m[..., mh:H - mh, mw:W - mw] = 1.0
            border_mask = m
            print(f"Border mask: scoring interior "
                  f"{H - 2 * mh} x {W - 2 * mw} of {H} x {W} "
                  f"(margin {mh}, {mw})")

    if args.truth:
        truth_flux = afits.getdata(args.truth).astype(np.float32)
        base = os.path.splitext(os.path.basename(args.input))[0]
        forward_check(y_flux, truth_flux, op, device,
                      os.path.join(args.out_dir, f"{base}_forward_check.png"))

    print(f"Running P4IP: {args.outer} outer x <= {args.inner} inner iters")
    x_counts, history = p4ip(
        y_counts, op, prox, counts_scale,
        n_outer=args.outer, n_inner=args.inner, beta=args.beta,
        lam0=args.lam0, lam_step=args.lam_step,
        eps=args.eps, border_mask=border_mask, rtol=args.rtol,
    )
    x_np = (x_counts[0, 0].cpu().numpy() / counts_scale).astype(np.float32)

    base = os.path.splitext(os.path.basename(args.input))[0]
    fits_out = os.path.join(args.out_dir, f"{base}_p4ip.fits")
    afits.writeto(fits_out, x_np, overwrite=True)

    # forward-model check on the OUTPUT: PSF * reconstruction vs. observed y
    recon_check(y_flux, x_np, op, device,
                os.path.join(args.out_dir, f"{base}_recon_check.png"))

    floor = history[-1]["nll_sat"]
    npix = history[-1]["npix"]
    red_dev = 2.0 * (history[-1]["poisson_nll_v"] - floor) / npix
    print(f"\nReduced deviance of reconstruction = {red_dev:.3f}")
    print("  (~1: fit good to shot noise;  >>1: underfit / forward-model "
          "mismatch;  <<1: --peak too low, fitting noise)")

    n_panels = 3 if args.truth else 2
    fig, axes = plt.subplots(1, n_panels + 1, figsize=(4 * (n_panels + 1), 4))
    show(axes[0], y_flux, "blurry input y", b='deep')
    show(axes[1], x_np, f"P4IP reconstruction\n({args.outer} outer iters)",
         b='deep')
    if args.truth:
        truth_np = afits.getdata(args.truth).astype(np.float32)
        sigma = sigma_clipped_std(truth_np)
        eps_disp = max(sigma, 1e-30)
        show(axes[2], norm01(np.arcsinh(truth_np / (10 * eps_disp))),
             "true sharp", b='deep')
    ax = axes[-1]
    its = [h["iter"] for h in history]
    ax.semilogy(its, [max(h["poisson_nll"] - floor, 1e-12) for h in history],
                marker="o", ms=3, label="NLL(x) $-$ floor")
    ax.semilogy(its, [max(h["poisson_nll_v"] - floor, 1e-12) for h in history],
                marker="s", ms=3, label="NLL(v) $-$ floor")
    ax.set_xlabel("outer iteration")
    ax.set_ylabel("Poisson NLL above saturated floor")
    ax.set_title("x rises toward the prior, v falls toward the data;\n"
                 "the pinch (+ residual -> 0) is the convergence signature",
                 fontsize=8)
    ax.legend(fontsize=7)
    fig.tight_layout()
    png_out = os.path.join(args.out_dir, f"{base}_p4ip.png")
    fig.savefig(png_out, dpi=150)
    plt.close(fig)

    print(f"\nWrote {fits_out}")
    print(f"Wrote {png_out}")


if __name__ == "__main__":
    main()