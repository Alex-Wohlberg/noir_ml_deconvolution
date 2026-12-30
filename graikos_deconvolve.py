"""
graikos_deconvolve.py

Deconvolution with the diffusion prior used as a DIFFERENTIABLE REGULARIZER,
following Graikos et al., "Diffusion Models as Plug-and-Play Priors"
(NeurIPS 2022), Algorithm 1 -- adapted to the star-field deconvolution
problem.

The key difference from pnp_deconvolve.py / deconv_diffusion_pnp.py
-------------------------------------------------------------------
Those scripts use the denoiser as a PROXIMAL OPERATOR: x <- D(x). That
replaces x with the posterior mean, which is provably lower-variance than
the truth (law of total variance), so every application shrinks dynamic
range -- measured on this model: 0.43x range at t=80, and flux decaying to
0.11 after 20 applications. In the loop the data term still demands the
total flux, so the shrunken peaks push flux outward = blobbing.

Graikos et al. never apply the denoiser to x. They use the DENOISING LOSS
as the regularizer and take a gradient step through the network:

    eps ~ N(0, I)
    x_t = sqrt(abar_t) * z(x) + sqrt(1 - abar_t) * eps
    R(x) = || eps - eps_theta(x_t, t) ||^2
    x  <- x - lr * grad_x [ data(x) + lambda * R(x) ]

R(x) is exactly the "how much does this look like a star field" score: it is
minimized when x is on the learned manifold, so its gradient VANISHES on a
clean star field (the identity property) instead of dragging it toward the
mean. Because R is differentiable it belongs in the SMOOTH term next to the
data fidelity -- so the diffusion prior and an L1/sparsity prox act
simultaneously every iteration rather than alternating.

Full objective solved here (proximal-gradient / FISTA):

    min_x  0.5||Cx - y||^2  +  lambda * E_{t,eps}||eps - eps_theta(x_t,t)||^2
                            +  tau*||x||_1     (prox, optional)
           s.t. x >= 0                          (projection, optional)

t is ANNEALED high -> low over the iterations, as in the paper ("we anneal
t from high to low values ... the first few iterations coarsely explore,
later iterations gradually reduce the temperature").

Usage:
  python graikos_deconvolve.py \
      --input patches/blurry/fits/grid_00002_original.fits \
      --truth patches/sharp/fits/grid_00002_original.fits \
      --psf-file psf_true.fits --flux-scale 21.69 \
      --iters 1500 --prior-weight auto --l1-thresh 8e-7
"""

import argparse
import math
import os

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm

from astropy.io import fits

from pnp_deconvolve import PSFOperator, load_model, gaussian_kernel


# ----------------------------------------------------------------------------
# Differentiable flux -> net-space transform (straight-through clipping)
# ----------------------------------------------------------------------------
def to_net_differentiable(x_flux, transform):
    """asinh + affine, with STRAIGHT-THROUGH clipping.

    to_net() hard-clips at [z_floor, z_ceil]; a hard clamp would zero the
    prior gradient for every pixel above the ceiling -- i.e. exactly the
    bright stars we care about. Straight-through keeps the clipped forward
    value but passes the gradient, so bright pixels still receive prior
    guidance.
    """
    z = torch.asinh(x_flux / transform.b) / transform.A
    z = z + (z.clamp(transform.z_floor, transform.z_ceil) - z).detach()
    if transform.net_scale is None:
        return z
    return z / transform.net_scale - 1.0


# ----------------------------------------------------------------------------
# The diffusion regularizer R(x) = ||eps - eps_theta(x_t, t)||^2
# ----------------------------------------------------------------------------
class DiffusionRegularizer:
    def __init__(self, model, schedule, transform, n_mc=1, denoiser=None):
        self.model = model
        self.schedule = schedule
        self.transform = transform
        self.n_mc = int(n_mc)          # Monte-Carlo samples of (eps) per step
        self.denoiser = denoiser       # DiffusionDenoiser, for --reg red
        self.cond = None               # ConditionalDenoiser, for red-cond/-uncond
        for p in self.model.parameters():
            p.requires_grad_(False)    # we differentiate w.r.t. x, not theta

    def red_cond_value_and_grad(self, x_flux, t, y_flux, unconditional=False):
        """RED with the CONDITIONAL model.

        unconditional=False -> D(x, y): the residual is the POSTERIOR score,
          so it double-counts the likelihood next to ||y - Ax||^2. Treat it
          as an ANCHOR toward the conditional model's answer, not a prior;
          its weight is an empirical knob, not a prior strength.
        unconditional=True  -> D(x, null): a genuine PRIOR score, valid only
          if the checkpoint was trained with --p-uncond > 0.
        """
        with torch.no_grad():
            xn = x_flux[0, 0].detach().cpu().numpy()
            # add_noise=False: see the note in red_value_and_grad. Both
            # denoisers default to True, which turns RED into sampling.
            d = self.cond.denoise(xn, t=int(t), add_noise=False,
                                  y_flux=None if unconditional else y_flux)
            d = torch.from_numpy(np.asarray(d, dtype=np.float32))[None, None]
            d = d.to(x_flux.device)
        resid = x_flux - d
        return float(0.5 * (x_flux * resid).sum()), resid

    def red_value_and_grad(self, x_flux, t):
        """RED regularizer (Romano, Elad & Milanfar 2017).

            R(x) = 0.5 * x^T (x - D(x))     =>     grad R(x) = x - D(x)

        The gradient is the denoising RESIDUAL, and it belongs in the
        GRADIENT step, never as a prox return value: a prox that returns
        x - D(x) makes the fixed point D(x) = 0, i.e. it converges to a
        blank image (and returns ~0 for a perfect star field, since there
        D(x) ~ x). No backprop through the network is needed here -- that
        is RED's practical advantage over the score form.
        """
        with torch.no_grad():
            xn = x_flux[0, 0].detach().cpu().numpy()
            # add_noise=False is REQUIRED, and both denoise() methods default
            # to True. With the default, D re-noises x to level t and then
            # denoises, i.e. it SAMPLES: the "gradient" x - D(x) is then
            # dominated by the freshly injected noise, has variance that does
            # not vanish at the optimum, and drives a random walk instead of a
            # descent. The symptom is R = 0.5*x^T(x - D(x)) going NEGATIVE
            # (impossible for a genuine RED value with a contractive D) --
            # which is exactly what the logs showed before this fix.
            d = self.denoiser.denoise(xn, t=int(t), steps=1, add_noise=False)
            d = torch.from_numpy(np.asarray(d, dtype=np.float32))[None, None]
            d = d.to(x_flux.device)
        resid = x_flux - d
        R = float(0.5 * (x_flux * resid).sum())
        return R, resid

    def value_and_grad(self, x_flux, t):
        """Returns (R, dR/dx_flux) at a given timestep t."""
        x = x_flux.detach().clone().requires_grad_(True)
        z = to_net_differentiable(x, self.transform)
        abar = self.schedule.alpha_bars[int(t)]
        tt = torch.full((z.shape[0],), int(t), device=z.device, dtype=torch.long)
        total = 0.0
        for _ in range(self.n_mc):
            eps = torch.randn_like(z)
            x_t = abar.sqrt() * z + (1 - abar).sqrt() * eps
            eps_hat = self.model(x_t, tt)
            total = total + ((eps - eps_hat) ** 2).sum()
        total = total / self.n_mc
        grad, = torch.autograd.grad(total, x)
        return float(total.detach()), grad.detach()


# ----------------------------------------------------------------------------
# Anchor mode: pull x toward the CONDITIONAL MODEL'S OWN ANSWER, not toward a
# fixed point of the denoiser
# ----------------------------------------------------------------------------
def anchor_solve(y_np, kernel, c, lam):
    """Exact solution of   min_x 0.5||Ax - y||^2 + (lam/2)||x - c||^2.

    Standard RED asks for x to be a FIXED POINT of the denoiser,
    min ||x - D(x)||, whose minimisers include over-smooth images (an MMSE
    denoiser contracts, so smooth images are its attractors). With a
    conditional model the more useful target is the model's own prediction
    from the blurry frame, c = S(y): "look like what the model says this
    observation should be", not "look like something the denoiser won't
    change".

    Because c is FIXED, the objective is convex quadratic and solvable in
    closed form -- no iterations, no step size, no annealing:

        (A^T A + lam I) x = A^T y + lam c
        X = (conj(K) Y + lam C) / (|K|^2 + lam)          (circular conv)

    lam -> 0   recovers the raw (ill-posed) inverse filter
    lam -> inf returns c itself, i.e. pure conditional sampling
    """
    H, W = y_np.shape
    k = np.asarray(kernel, dtype=np.float64); k = k / k.sum()
    pad = np.zeros((H, W)); kh, kw = k.shape
    pad[:kh, :kw] = k
    pad = np.roll(pad, (-(kh // 2), -(kw // 2)), axis=(0, 1))
    K = np.fft.rfft2(pad)
    num = np.conj(K) * np.fft.rfft2(y_np) + lam * np.fft.rfft2(c)
    den = (np.conj(K) * K).real + lam
    return np.fft.irfft2(num / den, s=(H, W))


# ----------------------------------------------------------------------------
# Solver
# ----------------------------------------------------------------------------
def solve(y, op, reg, transform, args, device, y_orig=None):
    H, W = y.shape[-2:]
    mask = torch.ones(1, 1, H, W, device=device)
    m = args.border_margin
    if m > 0:
        mask[..., :m, :] = 0; mask[..., -m:, :] = 0
        mask[..., :, :m] = 0; mask[..., :, -m:] = 0

    L = op.lipschitz((H, W), device)
    gamma = args.step_scale / L

    # annealed timestep ladder, high -> low (paper: "anneal t from high to low")
    T = reg.schedule.timesteps
    t_sched = np.geomspace(min(args.t_start, T - 1), max(args.t_end, 1),
                           args.iters).astype(int)

    x = y.clone()
    z_mom = x.clone()
    tk = 1.0
    lam = args.prior_weight if args.prior_weight != "auto" else None
    if lam is not None:
        lam = float(lam)
    hist = []
    log_every = max(1, args.iters // 10)

    for i in range(args.iters):
        t = int(t_sched[i])
        pt = z_mom if args.accel else x

        # --- data-fidelity gradient (linear flux space) ---
        resid = mask * (op.C(pt) - y)
        g_data = op.CT(resid)

        # --- diffusion-prior gradient (through the network) ---
        # Skip the prior once the anneal drops below --prior-t-min. Measured
        # on this model+patch, the RED gradient g = x - D(x) at the L1 answer
        # has cos(g, x - truth) = -0.47 / -0.46 / -0.27 at t = 5 / 20 / 50 but
        # +0.31 / +0.46 at t = 100 / 200. A step x <- x - gamma*lam*g only
        # reduces ||x - truth|| when that overlap is POSITIVE, so below
        # t ~ 75 the prior provably pushes the answer away from the truth.
        # A geomspace(200 -> 5) ladder spends 81% of its iterations under
        # t=100, so skipping them is also what makes this affordable on CPU.
        if args.reg == "none" or t < args.prior_t_min:
            # --reg none is the ABLATION CONTROL: identical solver, zero
            # prior, i.e. 0.5||Cx-y||^2 + L1 + nonneg with the same steps,
            # schedule and border mask. It is the baseline every prior mode
            # has to beat, and at ~300x cheaper per iteration it is also the
            # cheap way to explore L1 thresholds.
            R, g_prior = 0.0, torch.zeros_like(pt)
        elif args.reg == "red":
            R, g_prior = reg.red_value_and_grad(pt, t)
        elif args.reg in ("red-cond", "red-uncond"):
            R, g_prior = reg.red_cond_value_and_grad(
                pt, t, y_orig, unconditional=(args.reg == "red-uncond"))
        else:
            R, g_prior = reg.value_and_grad(pt, t)

        # auto-balance: set lambda so the prior gradient is `prior_frac` of
        # the data gradient in norm. The two live in different units (flux
        # vs net space, and dz/dx ~ 1/(b*A*s) ~ 3e5), so a hand-picked
        # lambda is nearly impossible to guess; this makes it interpretable.
        gd_n = float(g_data.norm()) + 1e-30
        gp_n = float(g_prior.norm()) + 1e-30
        if args.reg == "none" or t < args.prior_t_min:
            lam_eff = 0.0
        elif lam is None:
            # optional ramp: prior_frac -> prior_frac_end over the run. Early
            # iterations let the data term establish the source structure;
            # later ones tighten the "must be a fixed point of D" constraint.
            frac = args.prior_frac
            if args.prior_frac_end is not None:
                w = i / max(args.iters - 1, 1)
                frac = args.prior_frac + w * (args.prior_frac_end
                                              - args.prior_frac)
            lam_eff = frac * gd_n / gp_n
        else:
            lam_eff = lam

        g = g_data + lam_eff * g_prior
        x_new = pt - gamma * g

        # --- L1 / non-negativity prox ---
        # Non-negative soft-threshold: prox of tau*||x||_1 + indicator{x>=0}
        # is max(x - tau*gamma, 0). The threshold MUST be scaled by the step
        # gamma -- the previous form multiplied by gamma*L = step_scale, i.e.
        # it was off by a factor of L (~0.96 here, but arbitrary in general,
        # and it made the effective threshold independent of the step size).
        #
        # This is the only operator in the loop that CONCENTRATES flux: the
        # RED gradient x - D(x) pulls toward fixed points of the denoiser,
        # which are never delta functions (measured: prox applied repeatedly
        # to the truth settles at concentration ~0.18 vs truth 0.206, while
        # L1 reaches 0.7+). If you want bright sources to sharpen toward
        # point sources, this term is what does it.
        if args.l1_thresh > 0:
            x_new = torch.clamp(x_new - gamma * args.l1_thresh, min=0.0)
        elif args.nonneg:
            x_new = torch.clamp(x_new, min=0.0)

        if args.accel:
            tk_next = 0.5 * (1 + math.sqrt(1 + 4 * tk * tk))
            z_mom = x_new + ((tk - 1) / tk_next) * (x_new - x)
            tk = tk_next
        x = x_new

        if i % log_every == 0 or i == args.iters - 1:
            dfit = float(0.5 * (mask * (op.C(x) - y)).pow(2).sum())
            hist.append(dict(i=i, t=t, data=dfit, R=R, lam=lam_eff))
            print(f"  it {i:5d}/{args.iters}  t={t:4d}  "
                  f"0.5||Cx-y||^2={dfit:.4e}  R={R:.4e}  "
                  f"lam={lam_eff:.3e}  |gp|/|gd|={lam_eff*gp_n/gd_n:.3f}",
                  flush=True)
    return x, hist


def _sig_std(a, iters=5, k=3.0):
    a = np.asarray(a, np.float64).ravel().copy()
    for _ in range(iters):
        mm, s = np.median(a), np.std(a)
        keep = np.abs(a - mm) < k * s
        if keep.sum() in (0, a.size):
            break
        a = a[keep]
    return float(np.std(a))


def show(ax, img, title):
    lw = max(_sig_std(img), 1e-30)
    ax.imshow(img, origin="lower", cmap="gray",
              norm=AsinhNorm(linear_width=lw, vmin=float(img.min()),
                             vmax=float(img.max())))
    ax.set_title(title, fontsize=10); ax.axis("off")


def main():
    p = argparse.ArgumentParser(
        description="Graikos-style deconvolution: diffusion denoising loss "
                    "as a differentiable regularizer")
    p.add_argument("--input", required=True)
    p.add_argument("--truth", default=None)
    p.add_argument("--ckpt", default="checkpoints/flat_cnn_stars_v3_best.pt")
    p.add_argument("--transform-json",
                   default="checkpoints/flat_cnn_stars_v3_transform.json")
    p.add_argument("--psf-file", default="psf_true.fits")
    p.add_argument("--psf-sigma", type=float, default=None)
    p.add_argument("--flux-scale", type=float, default=21.69)
    p.add_argument("--iters", type=int, default=1500)
    p.add_argument("--step-scale", type=float, default=1.0)
    p.add_argument("--t-start", type=int, default=200,
                   help="anneal the diffusion timestep from here ...")
    p.add_argument("--t-end", type=int, default=5, help="... down to here")
    p.add_argument("--prior-weight", default="auto",
                   help="lambda on the diffusion term; 'auto' = balance "
                        "against the data gradient using --prior-frac")
    p.add_argument("--prior-frac", type=float, default=0.3,
                   help="with --prior-weight auto: |lam*g_prior| / |g_data|. "
                        "Higher = prioritize being a fixed point of D. NOTE "
                        "the blank image is also a fixed point, so values "
                        ">~1 collapse the reconstruction (3.0 gave 0%%).")
    p.add_argument("--prior-frac-end", type=float, default=None,
                   help="ramp prior-frac linearly to this value by the last "
                        "iteration (e.g. --prior-frac 0.1 --prior-frac-end "
                        "0.8: data first, manifold constraint last)")
    p.add_argument("--cond-ckpt", default="checkpoints_cond_diffusion/best.pt",
                   help="conditional-model checkpoint for --reg red-cond / "
                        "red-uncond")
    p.add_argument("--anchor-lam", type=float, default=1.0,
                   help="lambda for --reg anchor. Small => trust the data, "
                        "large => return the conditional sample itself.")
    p.add_argument("--anchor-steps", type=int, default=200,
                   help="reverse-diffusion steps used to build the anchor c")
    p.add_argument("--anchor-guidance", type=float, default=1.5)
    p.add_argument("--reg", choices=["none", "score", "red", "red-cond",
                                     "red-uncond", "anchor"], default="score",
                   help="score = Graikos: grad of ||eps - eps_theta||^2 "
                        "(backprops through the net). red = Romano/Elad/"
                        "Milanfar: grad is the denoising residual x - D(x), "
                        "no backprop needed. This is the "
                        "0.5||y-Ax||^2 + lam||x-D(x)||^2 objective.")
    p.add_argument("--n-mc", type=int, default=1,
                   help="Monte-Carlo eps samples per iteration (paper: 1)")
    p.add_argument("--l1-thresh", type=float, default=0.0,
                   help="additional L1 soft-threshold (0 = off)")
    p.add_argument("--prior-t-min", type=int, default=0,
                    help="disable the prior (and skip the network) once the "
                         "annealed t falls below this. The RED gradient only "
                         "points toward the truth at high t; see the note in "
                         "solve(). 0 = prior always on.")
    p.add_argument("--nonneg", action="store_true", default=True)
    p.add_argument("--accel", action="store_true", help="FISTA momentum")
    p.add_argument("--border-margin", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default="graikos_out")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, schedule, transform, cfg = load_model(args.ckpt,
                                                 args.transform_json, device)
    den = None
    cond = None
    if args.reg in ("red-cond", "red-uncond"):
        from cond_denoiser import ConditionalDenoiser
        cond = ConditionalDenoiser(args.cond_ckpt, device)
        if args.reg == "red-uncond" and cond.p_uncond <= 0:
            raise SystemExit(
                "--reg red-uncond needs a checkpoint trained with "
                "--p-uncond > 0 (classifier-free dropout); this one has "
                f"p_uncond={cond.p_uncond}. Retrain, or use --reg red-cond.")
    if args.reg == "red":
        from denoise_probe import DiffusionDenoiser
        den = DiffusionDenoiser(args.ckpt, args.transform_json)
    reg = DiffusionRegularizer(model, schedule, transform, n_mc=args.n_mc,
                               denoiser=den)
    reg.cond = cond

    # Divide into SHARP flux units -- the space the prior was trained in.
    # (For an already-sharp-scale input, e.g. the sigma=1.0 convolution test,
    # pass --flux-scale 1.0 rather than removing this.)
    y_np = fits.getdata(args.input).astype(np.float32) / args.flux_scale
    if args.psf_sigma is not None:
        op = PSFOperator(gaussian_kernel(args.psf_sigma), device)
    else:
        op = PSFOperator(fits.getdata(args.psf_file).astype(np.float64), device)
    y = torch.from_numpy(y_np)[None, None].to(device)
    print(f"Graikos-style PnP (denoising loss as differentiable regularizer)")
    print(f"  input {args.input} / flux-scale {args.flux_scale}")
    print(f"  t annealed {args.t_start} -> {args.t_end} over {args.iters} iters")
    print(f"  prior weight: {args.prior_weight} (frac={args.prior_frac})  "
          f"L1={args.l1_thresh:g}")

    if args.reg == "anchor":
        from cond_denoiser import ConditionalDenoiser
        cd = ConditionalDenoiser(args.cond_ckpt, device)
        y_raw = fits.getdata(args.input).astype(np.float32)
        print(f"[anchor] sampling c = S(y) once "
              f"(steps={args.anchor_steps}, guidance={args.anchor_guidance})")
        c = cd.sample(y_raw, steps=args.anchor_steps,
                      guidance=args.anchor_guidance, seed=args.seed)
        kern = (fits.getdata(args.psf_file).astype(np.float64)
                if args.psf_sigma is None else gaussian_kernel(args.psf_sigma))
        x_np = anchor_solve(y_np, kern, c, args.anchor_lam)
        x_np = np.clip(x_np, 0, None) if args.nonneg else x_np
        base = os.path.splitext(os.path.basename(args.input))[0]
        fits.PrimaryHDU(x_np.astype(np.float32)).writeto(
            os.path.join(args.out_dir, f"{base}_graikos.fits"), overwrite=True)
        print(f"[anchor] closed-form solve done (lam={args.anchor_lam})")
        if args.truth:
            tr = fits.getdata(args.truth).astype(np.float64)
            sl = np.s_[args.border_margin:-args.border_margin,
                       args.border_margin:-args.border_margin]
            print(f"[result] flux(x)/flux(truth) = "
                  f"{x_np[sl].sum()/tr[sl].sum():.4f}")
            print(f"[result] max(x)/max(truth)   = {x_np.max()/tr.max():.4f}")
            print(f"[result] RMSE                = "
                  f"{np.sqrt(np.mean((x_np-tr)[sl]**2)):.4e}")
        return

    # the conditional model needs the blurry frame in ORIGINAL flux units
    # (it divides by its own stored flux_ratio internally)
    # (PSFOperator exposes .C()/.CT(), not __call__; and this must be the
    # RAW observation, not a re-blurred version of it)
    y_orig = fits.getdata(args.input).astype(np.float32)
    x, hist = solve(y, op, reg, transform, args, device, y_orig=y_orig)
    x_np = x[0, 0].detach().cpu().numpy()

    base = os.path.splitext(os.path.basename(args.input))[0]
    fits.PrimaryHDU(x_np.astype(np.float32)).writeto(
        os.path.join(args.out_dir, f"{base}_graikos.fits"), overwrite=True)

    truth = None
    if args.truth:
        truth = fits.getdata(args.truth).astype(np.float64)
        sl = np.s_[args.border_margin:-args.border_margin,
                   args.border_margin:-args.border_margin]
        print(f"\n[result] flux(x)/flux(truth) = "
              f"{x_np[sl].sum()/truth[sl].sum():.4f}")
        print(f"[result] max(x)/max(truth)   = {x_np.max()/truth.max():.4f}")
        print(f"[result] RMSE                = "
              f"{np.sqrt(np.mean((x_np-truth)[sl]**2)):.4e}")

    n = 3 if truth is not None else 2
    fig, ax = plt.subplots(1, n + 1, figsize=(4.3 * (n + 1), 4.3))
    show(ax[0], y_np, "blurry input y")
    show(ax[1], x_np, f"Graikos PnP ({args.iters} it)")
    if truth is not None:
        show(ax[2], truth, "true sharp")
    ax[-1].semilogy([h["data"] for h in hist])
    ax[-1].set_title("data fidelity", fontsize=9)
    ax[-1].set_xlabel("logged iteration")
    fig.tight_layout()
    png = os.path.join(args.out_dir, f"{base}_graikos.png")
    fig.savefig(png, dpi=135); plt.close(fig)
    print(f"\nWrote {os.path.join(args.out_dir, base)}_graikos.fits")
    print(f"Wrote {png}")


if __name__ == "__main__":
    main()
