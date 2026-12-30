"""
pnp_deconvolve.py

Plug-and-Play proximal gradient descent (PnP-PGD) deconvolution using the
trained flat-CNN diffusion prior as the proximal operator.

The loop implements exactly the splitting we designed -- the transform
follows the learning, the physics stays linear:

    repeat:
      1. gradient step, LINEAR flux space:   x <- x - gamma * C^T (C x - y)
      2. transform:                          z = asinh(x / b) / A
      3. prox = diffusion denoise in z:      z <- denoise_from(q_sample(z, t))
      4. inverse transform:                  x = b * sinh(z * A)

Steps 2-4 are AsinhProx from flat_cnn_diffusion.py; the transform constants
(b, A) are loaded from the training sidecar JSON and asserted against the
checkpoint -- training and inference cannot silently disagree.

The forward operator C is PSF convolution. Provide the PSF via exactly one of:
  --psf-file        FITS file with an odd-sized kernel
  --psf-sigma       isotropic Gaussian, sigma in pixels
  --psf-grid        psf_grid.npz from estimate_psf.py (spatially varying;
                    requires --patch-x / --patch-y)
  --psf-from-image  FITS file of the FULL blurry image; the ePSF is measured
                    from bright, isolated stars (DAOStarFinder + EPSFBuilder)

The PSF is renormalized to unit sum -- after the flux-calibration saga, this
script refuses to quietly apply an un-normalized kernel. Optionally, a border
margin can be masked out of the data-fidelity term (--border-margin) to reduce
the patch-edge flux-leakage effect measured in flux_difference.py.

Usage (run from ~/noir_ml/mycode):
  python pnp_deconvolve.py \
      --ckpt flat_cnn_stars.pt \
      --transform-json flat_cnn_stars_transform.json \
      --input patches/blurry/fits/grid_00002_flip_v.fits \
      --psf-sigma 2.2 \
      --out-dir pnp_out

  # measured PSF from the global blurry image, with ground truth panels:
  python pnp_deconvolve.py --ckpt ... --transform-json ... \
      --input patches/blurry/fits/grid_00002_original.fits \
      --truth patches/sharp/fits/grid_00002_original.fits \
      --psf-from-image m31bK50.fits --iters 40
"""

import argparse
import math
import os
import komplot as kplt
import numpy as np
import torch
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm

from astropy.stats import SigmaClip, sigma_clipped_stats
from astropy.nddata import NDData
from astropy.table import Table
from photutils.detection import DAOStarFinder
from photutils.psf import extract_stars, EPSFBuilder

from astro_transforms import AsinhTransform
from flat_cnn_diffusion import FlatCNN, Schedule, AsinhProx, get_device
from astropy.io import fits as afits


# ----------------------------------------------------------------------------
# Forward operator: PSF convolution and its adjoint
# ----------------------------------------------------------------------------
class PSFOperator:
    """C x = psf * x  (convolution, 'same' padding);  C^T = correlation."""

    def __init__(self, kernel: np.ndarray, device: torch.device):
        k = np.asarray(kernel, dtype=np.float64)
        s = k.sum()
        if not math.isclose(s, 1.0, rel_tol=1e-6):
            print(f"[PSF] kernel sum = {s:.6g}; renormalizing to 1 "
                  f"(flux conservation)")
            k = k / s
        if k.shape[0] % 2 == 0 or k.shape[1] % 2 == 0:
            raise ValueError("PSF kernel must have odd dimensions")
        self.pad = (k.shape[0] // 2, k.shape[1] // 2)
        kt = torch.from_numpy(k.astype(np.float32))[None, None]  # (1,1,H,W)
        self.k = kt.to(device)
        self.k_flip = torch.flip(kt, dims=(-2, -1)).to(device)

    def C(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.k, padding=self.pad)

    def CT(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.k_flip, padding=self.pad)

    def lipschitz(self, shape, device, n_iter: int = 200) -> float:
        """Largest eigenvalue of C^T C via power iteration -> step size bound.

        n_iter=30 (the old default) UNDER-converges by ~6% on psf_true
        (0.9058 vs the converged 0.9630), which makes the step 1/L too large
        and gives results ~3% different from scico's PGM on the identical
        problem (scico's operator_norm(maxiter=20) lands within 0.7%). 200
        iterations agree with scico to 6 decimal places.
        """
        v = torch.randn(1, 1, *shape, device=device)
        v = v / v.norm()
        for _ in range(n_iter):
            v = self.CT(self.C(v))
            v = v / v.norm()
        return float((self.CT(self.C(v)) * v).sum() / (v * v).sum())

    @classmethod
    def from_blurry_image(cls, image: np.ndarray, device,
                          kernel_size: int = 25,
                          fwhm_guess: float = 5.0,
                          threshold_nsigma: float = 10.0,
                          max_stars: int = 50,
                          oversampling: int = 1):
        """Build a PSFOperator by measuring the ePSF from stars in `image`.

        `image` should be the FULL blurry field, not a 64x64 patch -- the
        method needs several bright, isolated stars to stack.
        """
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd")

        # 1. robust background stats -> detection threshold
        mean, median, std = sigma_clipped_stats(image, sigma=3.0)
        finder = DAOStarFinder(fwhm=fwhm_guess,
                               threshold=threshold_nsigma * std)
        sources = finder(image - median)
        if sources is None or len(sources) == 0:
            raise RuntimeError("No stars detected for PSF estimation")

        # 2. brightest first; drop stars too close to the border or to
        #    each other (blends bias the ePSF wings)
        sources.sort('flux', reverse=True)
        half = kernel_size // 2
        x, y = sources['xcentroid'], sources['ycentroid']
        h, w = image.shape
        in_bounds = ((x > half) & (x < w - half - 1) &
                     (y > half) & (y < h - half - 1))
        sources = sources[in_bounds]

        keep = []
        for i in range(len(sources)):
            d2 = ((sources['xcentroid'] - sources['xcentroid'][i]) ** 2 +
                  (sources['ycentroid'] - sources['ycentroid'][i]) ** 2)
            d2[i] = np.inf
            if d2.min() > kernel_size ** 2:
                keep.append(i)
            if len(keep) >= max_stars:
                break
        sources = sources[keep]
        if len(sources) < 5:
            raise RuntimeError(f"Only {len(sources)} isolated stars; "
                               "ePSF would be unreliable")

        # 3. extract stamps and stack into the effective PSF
        stars_tbl = Table()
        stars_tbl['x'] = sources['xcentroid']
        stars_tbl['y'] = sources['ycentroid']
        nddata = NDData(data=image - median)
        stars = extract_stars(nddata, stars_tbl, size=kernel_size)

        builder = EPSFBuilder(oversampling=oversampling, maxiters=10,
                              sigma_clip=SigmaClip(sigma=5.0),
                              progress_bar=False)
        epsf, fitted = builder(stars)

        kernel = np.asarray(epsf.data, dtype=np.float64)
        # 4. clip negative stacking noise; __init__ enforces unit sum
        kernel = np.clip(kernel, 0, None)

        print(f"[PSF] measured ePSF from {len(sources)} stars, "
              f"size={kernel.shape}, sum before norm={kernel.sum():.4g}")
        return cls(kernel, device)

class SeparationPenalty:
    """Penalize bright pixels within r_out of other bright pixels.

    R(x) = (lam/2) * sum( relu(x) . (K * relu(x)) ),  K = annulus kernel
    with zeros inside r_in (so a star doesn't penalize itself) and ones
    from r_in to r_out (pairs of distinct peaks inside r_out are penalized).
    Smooth in x>0, so it enters the PGD gradient step directly.
    """

    def __init__(self, r_in: float, r_out: float, weight: float,
                 device: torch.device):
        r = int(math.ceil(r_out))
        xs = np.arange(-r, r + 1)
        xx, yy = np.meshgrid(xs, xs)
        d = np.sqrt(xx**2 + yy**2)
        k = ((d > r_in) & (d <= r_out)).astype(np.float64)
        if k.sum() == 0:
            raise ValueError("empty annulus: need r_out > r_in")
        k /= k.sum()          # scale-free: 'mean neighbor flux in the ring'
        self.weight = weight
        self.pad = r
        self.k = torch.from_numpy(k.astype(np.float32))[None, None].to(device)

    def ring(self, x: torch.Tensor) -> torch.Tensor:
        xp = torch.clamp(x, min=0.0)
        return F.conv2d(xp, self.k, padding=self.pad)

    def value(self, x: torch.Tensor) -> float:
        xp = torch.clamp(x, min=0.0)
        return float(0.5 * self.weight * (xp * self.ring(x)).sum())

    def grad(self, x: torch.Tensor) -> torch.Tensor:
        # d/dx [ (lam/2) relu(x)^T K relu(x) ] = lam * (K relu(x)) . 1[x>0]
        return self.weight * self.ring(x) * (x > 0).to(x.dtype)

def gaussian_kernel(sigma: float, nsigma: float = 4.0) -> np.ndarray:
    """Odd-sized isotropic Gaussian kernel, unit sum."""
    r = int(math.ceil(nsigma * sigma))
    xs = np.arange(-r, r + 1)
    xx, yy = np.meshgrid(xs, xs)
    k = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    return k


# ----------------------------------------------------------------------------
# PnP-PGD
# ----------------------------------------------------------------------------
def pnp_pgd(y: torch.Tensor, op: PSFOperator, prox: AsinhProx,
            transform: AsinhTransform, n_iters: int = 30,
            step_scale: float = 0.9, sigma_start: float = None,
            sigma_end: float = None, border_margin: int = 0,
            verbose: bool = True, sep_penalty = None,
            nonneg: bool = False, nonneg_floor: float = 0.0,
            cool_iters: int = 0, data_loss: str = "l2",
            accel: str = "none"):
    """Run the PnP-PGD loop. y: (1,1,H,W) blurry patch, flux units.

    Returns (x, history) with history = list of dicts per iteration.

    cool_iters: warm-then-cool schedule. If > 0, hold sigma constant at
      sigma_start for the first (n_iters - cool_iters) iterations (the WARM
      phase -- the active prior fills in faint sources, building
      completeness), then anneal sigma_start -> sigma_end over the last
      cool_iters (the COOL phase -- the prox becomes ~deterministic, which
      freezes source positions and removes the stochastic per-run jitter
      measured at ~1.08 px, the dominant part of the position error). Pair
      with nonneg=True so the low-sigma cool phase does not ring. 0 = plain
      geometric schedule from sigma_start to sigma_end.

    nonneg: project each iterate onto {x >= nonneg_floor} after the prox.
      The data term reproduces a blurred point source most cheaply by
      pairing a bright core with a NEGATIVE trench around it (the trenches
      let Cx match y more precisely -- which is exactly why the ringing
      runs had the lowest objective). Stars cannot have negative flux, so
      snapping sub-floor pixels back up removes those trenches directly,
      letting sigma anneal to ~0 for maximum data fidelity WITHOUT ringing.
      This makes the loop a projected proximal-gradient method (projection
      onto a convex set); nonneg_floor > 0 allows a genuine sky pedestal.

    accel: "fista" adds Nesterov momentum around the gradient+prox step.
      Deconvolution with a Gaussian-ish PSF is severely ill-conditioned
      (cond(C^T C) ~ 1e8 for sigma=2), and plain gradient descent (Landweber)
      converges as O(kappa) -- it fixes coarse/bright structure fast but
      crawls on the fine/high-frequency structure, so the data residual is
      still large after a few hundred iters. FISTA converges as O(sqrt(kappa)),
      dramatically faster on exactly this regime. The diffusion prox is
      nonlinear and stochastic so the classical convergence proof does not
      apply; we use ADAPTIVE RESTART (reset the momentum whenever the
      objective rises) to keep the acceleration stable. "none" = plain PGD.
    """
    device = y.device
    H, W = y.shape[-2:]

    # step size from the operator's Lipschitz constant
    L = op.lipschitz((H, W), device)
    gamma = step_scale / L

    # residual-noise schedule for the prox (flux units), geometric decay
    if sigma_start is None:
        sigma_start = 20.0 * transform.noise_sigma
    if sigma_end is None:
        sigma_end = transform.noise_sigma
    if 0 < cool_iters < n_iters:
        warm = n_iters - cool_iters
        sigmas = np.concatenate([
            np.full(warm, sigma_start),                          # warm: hold
            np.geomspace(sigma_start, sigma_end, cool_iters),    # cool: anneal
        ])
    else:
        sigmas = np.geomspace(sigma_start, sigma_end, n_iters)

    # optional border mask on the data-fidelity residual (edge-leakage guard)
    mask = torch.ones(1, 1, H, W, device=device)
    if border_margin > 0:
        mask[..., :border_margin, :] = 0
        mask[..., -border_margin:, :] = 0
        mask[..., :, :border_margin] = 0
        mask[..., :, -border_margin:] = 0

    kplt.imview(mask[0][0])
    input()
    x = y.clone()  # init at the observation
    z = x.clone()          # FISTA extrapolation point (== x when accel="none")
    t_mom = 1.0            # FISTA momentum coefficient
    prev_obj = float("inf")
    history = []
    for it in range(n_iters):
        # gradient is evaluated at the extrapolated point z (FISTA) or at x
        pt = z if accel == "fista" else x
        # 1. gradient step in LINEAR flux space (data term + separation term)
        residual = op.C(pt) - y
        if data_loss == "l1":
            # L1 data fidelity: subgradient C^T sign(r), step scaled by the
            # current residual level so magnitudes match the L2 step early on.
            # sign(r) gives every residual the SAME gradient magnitude, so
            # faint sources (tiny residuals that L2 ignores) get as strong a
            # pull as bright stars -- measured +10 pts detection completeness
            # at matched convergence. Trade-off: total flux converges slowly
            # (~0.4x at 300 iters), so use this as a DETECTION mode; measure
            # fluxes by forced photometry, not from these pixel values.
            g = op.CT(mask * torch.sign(residual))
            step = gamma * float(residual.abs().median())
        else:
            g = op.CT(mask * residual)
            step = gamma
        if sep_penalty is not None:
            g = g + sep_penalty.grad(pt)
        x_new = pt - step * g
        # 2-4. asinh -> diffusion prox -> inverse asinh (inside AsinhProx)
        x_new = prox(x_new, sigma_flux=float(sigmas[it]))
        # 5. non-negativity projection (removes the L2 ringing trenches)
        if nonneg:
            x_new = x_new.clamp(min=nonneg_floor)

        obj = float(0.5 * (mask * (op.C(x_new) - y)).pow(2).sum())

        if accel == "fista":
            if obj > prev_obj:                 # adaptive restart: momentum
                t_mom = 1.0                    # was overshooting -> reset
                z = x_new
            else:
                t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_mom * t_mom))
                z = x_new + ((t_mom - 1.0) / t_next) * (x_new - x)
                t_mom = t_next
            prev_obj = obj
        x = x_new
        sigma_model = transform.sigma_flux_to_model(float(sigmas[it]))
        t = prox.schedule.sigma_to_t(sigma_model)
        entry = {"iter": it, "objective": obj,
                 "sigma_flux": float(sigmas[it]), "t": t}
        if sep_penalty is not None:
            entry["sep_penalty"] = sep_penalty.value(x)
        history.append(entry)
        if verbose:
            print(f"  iter {it+1:3d}/{n_iters}  0.5||Cx-y||^2 = {obj:.6e}  "
                  f"sigma_flux = {sigmas[it]:.3e}  (t = {t})")
    return x, history


# ----------------------------------------------------------------------------
# I/O + main
# ----------------------------------------------------------------------------
def load_model(ckpt_path: str, transform_json: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt["config"]
    if cfg.get("transform") is None:
        raise ValueError("checkpoint has no transform config -- was this "
                         "trained with the asinh pipeline?")
    transform = AsinhTransform.load(transform_json)
    transform.assert_matches(cfg["transform"])  # drift protection

    dil = tuple(cfg.get("dilations") or (1, 2, 3, 4, 4, 3, 2, 1))
    model = FlatCNN(in_channels=1, base=cfg["base"], t_dim=128,
                    dilations=dil).to(device)
    # Prefer the EMA weights when present: they are the averaged (and
    # markedly better) parameters from a long run. Fall back to the live
    # weights for older checkpoints that predate EMA.
    state = ckpt.get("ema") or ckpt["model"]
    model.load_state_dict(state)
    model.eval()
    schedule = Schedule(timesteps=cfg["timesteps"], device=device)
    return model, schedule, transform, cfg


def _sigma_clipped_std(a, iters=5, k=3.0):
    a = np.asarray(a, dtype=np.float64).ravel().copy()
    for _ in range(iters):
        med, std = np.median(a), np.std(a)
        keep = np.abs(a - med) < k * std
        if keep.sum() == 0:
            return float(std)
        a = a[keep]
    return float(np.std(a))


def show(ax, img, title, b='deep'):
    """Patch display.

    b=None     -> LINEAR (default): straight intensity mapping between the
                  1st and 99.5th percentiles.
    b='deep'   -> asinh with linear width = this image's own noise sigma.
    b='gentle' -> mild asinh (linear width = 10% of the percentile span).
    b=<number> -> asinh with an explicit softening.
    """
    if b is None:
        vmin, vmax = np.percentile(img, [1, 100])
        if vmax <= vmin:
            vmax = vmin + 1e-30
        ax.imshow(img, origin="lower", cmap="gray", vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
        return
    if isinstance(b, str) and b == "gentle":
        vmin, vmax = np.percentile(img, [1, 100])
        lw = max(1e-8, 0.1 * (vmax - vmin))
    else:
        sigma = _sigma_clipped_std(img)
        lw = max(sigma if (isinstance(b, str) and b == "deep")
                 else float(b), 1e-30)
        vmin = float(img.min())
        vmax = float(img.max())
        if vmax <= vmin:
            vmax = vmin + lw
    ax.imshow(img, origin="lower", cmap="gray",
              norm=AsinhNorm(linear_width=lw, vmin=vmin, vmax=vmax))
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def main():
    p = argparse.ArgumentParser(description="PnP-PGD deconvolution with "
                                            "diffusion prior")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--transform-json", required=True)
    p.add_argument("--input", required=True, help="blurry FITS patch")
    p.add_argument("--truth", default=None, help="optional sharp FITS patch "
                                                 "for visual comparison")
    p.add_argument("--psf-file", default=None, help="FITS file with the PSF "
                                                    "kernel (odd-sized)")
    p.add_argument("--psf-sigma", type=float, default=None,
                   help="Gaussian PSF sigma in px (if no --psf-file)")
    p.add_argument("--psf-grid", default=None,
                   help="psf_grid.npz from estimate_psf.py (spatially "
                        "varying PSF lookup table)")
    p.add_argument("--patch-x", type=float, default=None,
                   help="patch center x in parent-image px (with --psf-grid)")
    p.add_argument("--patch-y", type=float, default=None,
                   help="patch center y in parent-image px (with --psf-grid)")
    p.add_argument("--psf-from-image", default=None,
                   help="FITS file of the FULL blurry image; measure the "
                        "ePSF from its stars (DAOStarFinder + EPSFBuilder)")
    p.add_argument("--psf-kernel-size", type=int, default=25,
                   help="odd stamp/kernel size for --psf-from-image")
    p.add_argument("--save-psf", default=None,
                   help="with --psf-from-image: also write the measured "
                        "kernel to this FITS path for reproducible reuse "
                        "via --psf-file")
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--step-scale", type=float, default=0.9,
                   help="gamma = step_scale / ||C||^2 (keep < 1)")
    p.add_argument("--sigma-start", type=float, default=None,
                   help="prox noise schedule start, flux units "
                        "(default 20x noise sigma)")
    p.add_argument("--sigma-end", type=float, default=None,
                   help="prox noise schedule end (default noise sigma)")
    p.add_argument("--border-margin", type=int, default=0,
                   help="mask this many border px out of the data term "
                        "(edge-leakage guard)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default="pnp_out")
    p.add_argument("--prox-steps", type=int, default=1,
                   help="diffusion prox strength: 1 = one-step Tweedie "
                        "(sharp peaks, higher RMSE); >1 = strided DDIM "
                        "(stronger projection -> lower RMSE, better source "
                        "completeness, softer peaks). 4 is a good default.")
    p.add_argument("--prox-eta", type=float, default=0.0,
                   help="ancestral-noise level for the multi-step prox "
                        "(0 = deterministic DDIM)")
    p.add_argument("--nonneg", action="store_true",
                   help="project each iterate onto x >= nonneg-floor. Removes "
                        "the L2 ringing trenches directly (flux can't be "
                        "negative), so sigma can anneal to ~0 for best data "
                        "fidelity without rings. Recommended with a descending "
                        "schedule (e.g. --sigma-start 1e-6 --sigma-end 1e-8).")
    p.add_argument("--nonneg-floor", type=float, default=0.0,
                   help="lower bound for --nonneg (0 = pure non-negativity; "
                        "set to a sky pedestal level if the patches have one)")
    p.add_argument("--data-loss", choices=["l2", "l1"], default="l2",
                   help="data-fidelity loss. l1 = detection mode: equal "
                        "gradient pull for faint and bright sources "
                        "(+10 pts completeness in tests) but total flux "
                        "converges slowly -- pair with forced photometry "
                        "for flux measurements. l2 = standard Gaussian "
                        "likelihood (accurate flux).")
    p.add_argument("--accel", choices=["none", "fista"], default="none",
                   help="fista = Nesterov momentum (with adaptive restart) on "
                        "the gradient step. Deconvolution is ill-conditioned "
                        "(cond ~1e8 for a sigma=2 Gaussian); plain PGD crawls "
                        "on high frequencies. FISTA converges far faster -- use "
                        "it if the objective plateaus with the residual still "
                        "high.")
    p.add_argument("--cool-iters", type=int, default=0,
                   help="warm-then-cool schedule: hold sigma at --sigma-start "
                        "for all but the last COOL_ITERS iters, then anneal to "
                        "--sigma-end. Freezes source positions (cuts the "
                        "stochastic prox jitter) while keeping completeness. "
                        "Use with --nonneg, e.g. --cool-iters 30 --sigma-end 1e-8.")
    p.add_argument("--sep-weight", type=float, default=0.0,
                   help="strength of the min-separation penalty (0 = off)")
    p.add_argument("--sep-inner", type=float, default=1.5,
                   help="inner radius px: neighbors closer than this are "
                        "exempt (a star's own footprint)")
    p.add_argument("--sep-outer", type=float, default=6.0,
                   help="outer radius px: peaks within this distance of "
                        "each other are penalized")
    p.add_argument("--flux-scale", type=float, default=None,
                   help="divide the blurry input by this factor to bring it "
                        "into SHARP flux units (exposure-time + zero-point "
                        "calibration; per Knut). Use the global value from "
                        "calibrate_flux_scale.py.")
    p.add_argument("--flux-scale-from-truth", action="store_true",
                   help="estimate the scale from this patch pair as "
                        "sum(blurry)/sum(sharp); requires --truth. "
                        "Diagnostic use only -- prefer --flux-scale.")
    args = p.parse_args()


    n_psf_sources = sum(v is not None for v in
                        (args.psf_file, args.psf_sigma,
                         args.psf_grid, args.psf_from_image))
    if n_psf_sources != 1:
        p.error("provide exactly one of --psf-file / --psf-sigma / "
                "--psf-grid / --psf-from-image")
    if args.psf_grid and (args.patch_x is None or args.patch_y is None):
        p.error("--psf-grid requires --patch-x and --patch-y (the patch "
                "center in parent-image pixels)")
    if args.save_psf and not args.psf_from_image:
        p.error("--save-psf only makes sense with --psf-from-image")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = get_device()
    print(f"Device: {device}")

    model, schedule, transform, cfg = load_model(
        args.ckpt, args.transform_json, device)
    print(f"Prior: {args.ckpt} (timesteps={cfg['timesteps']})")
    print(f"Transform: {transform}")
    prox = AsinhProx(model, schedule, transform,
                     n_steps=args.prox_steps, eta=args.prox_eta)
    if args.prox_steps > 1:
        print(f"Prox: {args.prox_steps}-step DDIM (eta={args.prox_eta})")

    from astropy.io import fits as afits
    y_np = afits.getdata(args.input).astype(np.float32)
    if args.flux_scale_from_truth:
        if args.truth is None:
            p.error("--flux-scale-from-truth requires --truth")
        truth_for_scale = afits.getdata(args.truth).astype(np.float64)
        scale = float(y_np.sum() / truth_for_scale.sum())
        print(f"[flux] scale from this pair: sum(y)/sum(truth) = {scale:.6g}")
    elif args.flux_scale is not None:
        scale = float(args.flux_scale)
        print(f"[flux] applying user-supplied scale = {scale:.6g}")
    else:
        scale = 1.0
        print("[flux] WARNING: no --flux-scale given; assuming blurry and "
              "sharp share flux units. If sums differ, results will be "
              "biased (prior/data-term amplitude mismatch).")
    y_np = y_np / scale
    y = torch.from_numpy(y_np)[None, None].to(device)

    # ---- build the forward operator from exactly one PSF source ----
    if args.psf_grid:
        from estimate_psf import PSFLookup
        lut = PSFLookup.load(args.psf_grid)
        kernel = lut.at(args.patch_x, args.patch_y)
        print(f"PSF from grid at ({args.patch_x:.0f}, {args.patch_y:.0f}); "
              f"grid shape {lut.kernels.shape[:2]}")
        op = PSFOperator(kernel, device)
    elif args.psf_file:
        kernel = afits.getdata(args.psf_file).astype(np.float64)
        op = PSFOperator(kernel, device)
    elif args.psf_from_image:
        full_img = afits.getdata(args.psf_from_image).astype(np.float64)
        print(f"Measuring ePSF from {args.psf_from_image} "
              f"(shape {full_img.shape})")
        op = PSFOperator.from_blurry_image(
            full_img, device, kernel_size=args.psf_kernel_size)
        if args.save_psf:
            afits.writeto(args.save_psf,
                          op.k[0, 0].cpu().numpy().astype(np.float64),
                          overwrite=True)
            print(f"Saved measured PSF kernel -> {args.save_psf} "
                  f"(reuse with --psf-file for reproducible runs)")
    else:
        kernel = afits.getdata('/home/alex/noir_ml/mycode/psf_measured.fits').astype(np.float64)
        op = PSFOperator(kernel, device)
    sep = None
    if args.sep_weight > 0:
        sep = SeparationPenalty(args.sep_inner, args.sep_outer,
                                args.sep_weight, device)
        print(f"Separation penalty: weight={args.sep_weight}, "
              f"annulus {args.sep_inner}-{args.sep_outer}px")

    print(f"Running PnP-PGD: {args.iters} iters, border margin "
          f"{args.border_margin}px")
    if args.nonneg:
        print(f"Non-negativity projection ON (floor = {args.nonneg_floor:.3g})")
    x, history = pnp_pgd(
        y, op, prox, transform, n_iters=args.iters,
        step_scale=args.step_scale, sigma_start=args.sigma_start,
        sigma_end=args.sigma_end, border_margin=args.border_margin, sep_penalty = sep,
        nonneg=args.nonneg, nonneg_floor=args.nonneg_floor, cool_iters=args.cool_iters,
        data_loss=args.data_loss, accel=args.accel
    )
    x_np = x[0, 0].cpu().numpy()

    # ---- outputs ----
    base = os.path.splitext(os.path.basename(args.input))[0]
    fits_out = os.path.join(args.out_dir, f"{base}_pnp.fits")
    afits.writeto(fits_out, x_np, overwrite=True)

    n_panels = 3 if args.truth else 2
    fig, axes = plt.subplots(1, n_panels + 1, figsize=(4 * (n_panels + 1), 4))
    show(axes[0], y_np, "blurry input y")
    show(axes[1], x_np, f"PnP-PGD reconstruction\n({args.iters} iters)")
    if args.truth:
        truth_np = afits.getdata(args.truth).astype(np.float32)
        show(axes[2], truth_np, "true sharp")
    ax = axes[-1]
    ax.semilogy([h["objective"] for h in history])
    ax.set_xlabel("iteration"); ax.set_ylabel(r"$\frac{1}{2}||Cx-y||^2$")
    ax.set_title("data-fidelity objective", fontsize=9)
    fig.tight_layout()
    png_out = os.path.join(args.out_dir, f"{base}_pnp.png")
    fig.savefig(png_out, dpi=150)
    plt.close(fig)

    print(f"\nWrote {fits_out}")
    print(f"Wrote {png_out}")
    print("Reminder: monitor the objective curve -- oscillation late in the "
          "run means the prox is fighting the data term (lower --step-scale "
          "or raise --sigma-end).")


if __name__ == "__main__":
    main()