"""
admm_diffusion_linear.py

PnP-ADMM deconvolution with a LINEAR-domain conditional diffusion prior.
Duplicate of admm_diffusion_deconvolve.py, retargeted at the checkpoints from
train_conditional_diffusion_linear.py, whose model no longer works in the asinh
domain. The ADMM itself is unchanged:

    minimize  0.5||Ax - b||^2 + lam * Psi(z)     s.t.  z - x = 0

    x^{k+1} = F^-1[ (conj(K) B + rho F(z^k - u^k)) / (|K|^2 + rho) ]   EXACT
    z^{k+1} = D_sigma( x^{k+1} + u^k )        <- diffusion prior plugged in here
    u^{k+1} = u^k + x^{k+1} - z^{k+1}         <- dual ascent

What actually changes for a linear-domain model
-----------------------------------------------
1. The normalization is affine, so `ideal_norm.inverse` is no longer explosive.
   The old clamp existed because normalized 1.2 -> 2.6e4 flux and 2.0 -> inf in
   float32 through sinh. Here normalized 1.2 -> 2136 flux, linearly. The clamp
   is kept, but its meaning is now a plain physical box (flux in [0, hi]), not
   an overflow guard -- so --clamp-hi is safe to raise or drop.

2. The null token is NOT zeros. This model was trained with NULL_TOKEN = -1.0
   because a real observed patch sits at ~2e-4 in stored linear units, making
   all-zeros indistinguishable from a genuine faint patch. The value is read
   from the checkpoint's `null_token` key rather than assumed. This is why the
   chain is duplicated here instead of imported from red_pnp_deconvolve, whose
   tweedie_chain hardcodes `null = torch.zeros_like(y_z)` and would silently
   feed an in-distribution patch as the "unconditional" branch whenever
   --guidance != 1.

3. sigma_z = sqrt(lam/rho) MEANS SOMETHING ELSE, and tuned values do not carry
   over. sigma_z is in normalized units, and the two domains put the field at
   wildly different places on that scale:

       same sigma_z = 0.0577      asinh domain -> 0.0080 flux (at background)
                                  linear domain -> 102.7 flux
                                  ratio ~1.3e4

   So lam/rho from the asinh runs (lam 0.01, rho 3.0) will not reproduce the
   asinh operating point -- and no lam can, because the schedule's floor is
   sigma(t=0) = 0.0064 normalized = 11.4 flux, already above the ideal field's
   99.9th percentile of 6.09. The prior cannot be called gently in this domain
   at the p100 anchor. Expect it to act as an aggressive smoother, and read the
   [scale] block this script prints at startup before trusting any tuning.

   The practical consequence: t, floored at --t-min and capped at --t-max, is
   the only dial with physical meaning here. lam and rho only select it.

Domains
-------
x, z, u all live in PHYSICAL FLUX, because A is linear only there. The denoiser
wraps norm.json's forward/inverse around the model call. Both the observed and
ideal normalizations are `linear` for these checkpoints.

Usage:
python admm_diffusion_linear.py \
    --ckpt /home/alex/noir_ml/global/ml-decon/checkpoints_cond_diffusion_linear_p100/best.pt \
    --data-dir /home/alex/noir_ml/global/ml-decon/data/m31bK50_linear_p100 \
    --split val --indices 0:16 --psf-file psf_50_true.fits \
    --iters 200 --denoise-steps 4 --rho 3.0 --rho-scale 1.0 --lam 0.01 \
    --eta 0.0 --renoise --t-min 1 --t-max 75 \
    --n-show 0 --log-every 50 --out-dir admm_linear_out

--data-dir MUST be the gen_data_linear.py output, not the asinh m31bK50. The
patches on disk carry no domain label, so pointing this at the asinh dataset
gives correct-looking arrays in the wrong domain; check_domain() below refuses
that case rather than producing plausible garbage.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from red_pnp_deconvolve import (TorchNorm, load_checkpoint, load_kernel,
                                gaussian_kernel, make_otf, model_eps,
                                parse_indices, show)
from cond_sample_npy import find_peaks, concentration
from train_conditional_diffusion_linear import cosine_alpha_bar


# ----------------------------------------------------------------------------
# The paper's timestep heuristic
# ----------------------------------------------------------------------------
def sigma_of_t(alpha_bar: torch.Tensor) -> torch.Tensor:
    """Equivalent additive-noise std of each timestep: sqrt((1-abar)/abar)."""
    return ((1.0 - alpha_bar) / alpha_bar).sqrt()


def t_for_sigma(sigmas: torch.Tensor, sigma: float, t_max: int,
                t_min: int = 1) -> int:
    """t whose noise variance is closest to sigma^2, clamped to [t_min, t_max].

    In this domain the clamps do nearly all the work: sigma(t=0) already
    corresponds to 11.4 flux units, so any sigma_z below that -- which is most
    sensible ADMM operating points -- pins t at t_min regardless of lam/rho.
    """
    t = int(torch.argmin((sigmas - float(sigma)).abs()).item())
    return max(int(t_min), min(t, int(t_max)))


# ----------------------------------------------------------------------------
# z-update chain
# ----------------------------------------------------------------------------
@torch.no_grad()
def tweedie_chain_linear(model, z, y_z, t0, n_steps, alpha_bar, null_token,
                         guidance=1.0, has_null=False, eta=0.0, generator=None,
                         clamp=(0.0, 1.0), renoise=False, trace=None):
    """DDIM reverse chain from t0 down to 0, in the model's LINEAR domain.

    Duplicated from red_pnp_deconvolve.tweedie_chain. The DDIM arithmetic is
    identical; two things differ and both would be silent bugs if this were
    imported instead:

    * `null` is built from `null_token` (-1.0 for these checkpoints), not from
      zeros. Zeros are a valid null token only in the asinh domain, where a real
      patch is far from 0. Here the background sits at ~2e-4 normalized, so the
      zeros "unconditional" branch would just be a faint conditional one.
    * the clamp bounds a physical flux box rather than guarding a sinh overflow.

    n_steps=1 is the bare Tweedie step. It is not a usable denoiser on its own:
    E[x_0 | x_t] at small t is nearly the identity by construction, and this
    checkpoint's identity_frac=0.15 term trains it to be exactly that on the
    clean manifold. Sharpness is a property of the ITERATED chain.

    renoise=True does a proper forward diffusion to level t0,
    x_t = sqrt(abar)*z + sqrt(1-abar)*eps, instead of the deterministic rescale
    x_t = sqrt(abar)*z. Use it when the input is CLEANER than its timestep
    implies, which is the case late in an ADMM run. Note the tension this
    creates in the linear domain: without --renoise the model is fed a too-clean
    input and does nothing, but with it the injected noise is at least 11.4 flux
    units (sigma(t=0)), which is above the field's 99.9th percentile. There is
    no setting between those two at the p100 anchor.
    """
    dt = z.dtype
    alpha_bar = alpha_bar.to(dt)
    x_t = alpha_bar[int(t0)].sqrt() * z
    if renoise:
        x_t = x_t + (1 - alpha_bar[int(t0)]).sqrt() * torch.randn(
            z.shape, device=z.device, generator=generator, dtype=dt)
    grid = np.unique(np.linspace(0, int(t0), max(int(n_steps), 1)).astype(int))[::-1]
    null = torch.full_like(y_z, float(null_token))
    z0_prev = None

    for i, t_cur in enumerate(grid):
        ab_t = alpha_bar[int(t_cur)]
        tt = torch.full((z.shape[0],), int(t_cur), device=z.device,
                        dtype=torch.long)
        eps = model_eps(model, x_t, y_z, tt)
        if guidance != 1.0:
            if not has_null:
                raise ValueError("--guidance != 1 needs a checkpoint trained "
                                 "with p_uncond > 0 (null token is untrained "
                                 "otherwise)")
            eps = (model_eps(model, x_t, null, tt) * (1 - guidance)
                   + eps * guidance)
        z0 = (x_t - (1 - ab_t).sqrt() * eps) / ab_t.sqrt()
        if clamp is not None:
            # A physical box, not an overflow guard: the linear inverse is
            # affine, so clamp[1]=1.0 simply caps flux at the normalization's
            # hi (the brightest TRAIN pixel) and clamp[0]=0.0 is nonnegativity.
            # Unlike the asinh case, exceeding the box is merely out of the
            # training support, not numerically explosive.
            frac_lo = float((z0 < clamp[0]).float().mean())
            frac_hi = float((z0 > clamp[1]).float().mean())
            z0 = z0.clamp(clamp[0], clamp[1])
        else:
            frac_lo = frac_hi = 0.0

        last = (i + 1 == len(grid))
        if not last:
            ab_n = alpha_bar[int(grid[i + 1])]
            s = eta * ((1 - ab_n) / (1 - ab_t)).sqrt() * (1 - ab_t / ab_n).sqrt()
            det_raw = float(1 - ab_n - s ** 2)      # BEFORE the clamp at 0
            det = (1 - ab_n - s ** 2).clamp(min=0).sqrt()

        if trace is not None:
            n = z0.numel()
            trace.append({
                "step": i,
                "t": int(t_cur),
                "t_next": int(grid[i + 1]) if not last else 0,
                "dz0_rms": (float(torch.linalg.vector_norm(z0 - z0_prev))
                            / n ** 0.5) if z0_prev is not None else float("nan"),
                "z0_rms": float(torch.linalg.vector_norm(z0)) / n ** 0.5,
                "eps_rms": float(torch.linalg.vector_norm(eps)) / n ** 0.5,
                "det_coef": float(det) if not last else float("nan"),
                "noise_coef": float(s) if not last else float("nan"),
                "det_zeroed": bool(det_raw < 0) if not last else False,
                "clamp_frac_lo": frac_lo,
                "clamp_frac_hi": frac_hi,
            })

        if last:
            return z0
        z0_prev = z0
        x_t = ab_n.sqrt() * z0 + det * eps
        if eta > 0:
            x_t = x_t + s * torch.randn(x_t.shape, device=x_t.device,
                                        generator=generator, dtype=dt)
    return z0


@torch.no_grad()
def diffusion_denoise(model, v_flux, y_z, sigma_z, n_steps, alpha_bar, sigmas,
                      ideal_norm, null_token, t_max=75, t_min=1, guidance=1.0,
                      has_null=False, eta=0.0, generator=None,
                      clamp=(0.0, 1.0), renoise=False, trace=None):
    """Map v's noise level to a timestep, run the reverse chain from there."""
    z = ideal_norm.forward(v_flux)
    t0 = t_for_sigma(sigmas, sigma_z, t_max, t_min)
    z0 = tweedie_chain_linear(model, z, y_z, t0, n_steps, alpha_bar, null_token,
                              guidance=guidance, has_null=has_null, eta=eta,
                              generator=generator, clamp=clamp,
                              renoise=renoise, trace=trace)
    return ideal_norm.inverse(z0), t0


# ----------------------------------------------------------------------------
def check_domain(ck, data_dir: Path):
    """Refuse an asinh checkpoint, or a --data-dir in the wrong domain.

    The .npy patches carry no domain label, so an asinh dataset fed to a linear
    model produces arrays that look fine and photometry that is quietly wrong.
    The dataset's own norm.json is the label; compare it to the checkpoint's.
    """
    if ck.get("state_domain") != "linear":
        raise SystemExit(
            f"[domain] checkpoint state_domain={ck.get('state_domain')!r}, "
            f"expected 'linear'. This script is for "
            f"train_conditional_diffusion_linear.py checkpoints; use "
            f"admm_diffusion_deconvolve.py for the asinh ones.")

    if not data_dir.exists():
        raise SystemExit(
            f"[domain] --data-dir {data_dir} does not exist. The p100 linear "
            f"dataset is generated by gen_data_linear.py; on this machine run\n"
            f"    ./run_gen_linear_p100.sh\n"
            f"(~500 MB, CPU only). Note the checkpoint may have been trained on "
            f"a copy of it elsewhere -- regenerating from the same config and "
            f"seed reproduces the same normalization, which check_domain "
            f"verifies against the checkpoint.")
    missing = [f"{split}_{kind}.npy"
               for split in ("train", "val") for kind in ("observed", "ideal")
               if not (data_dir / f"{split}_{kind}.npy").exists()]
    if len(missing) == 4:
        raise SystemExit(
            f"[domain] {data_dir} exists but contains no patch arrays "
            f"({', '.join(missing)}). Generate them with "
            f"./run_gen_linear_p100.sh.")

    norm_path = data_dir / "norm.json"
    if not norm_path.exists():
        print(f"[domain] WARNING: no norm.json in {data_dir}; cannot verify the "
              f"patches are in the checkpoint's domain. If these are asinh "
              f"patches every number below will be wrong.")
        return
    ds = json.loads(norm_path.read_text())
    for key in ("observed", "ideal"):
        method = ds.get(key, {}).get("method")
        if method != "linear":
            raise SystemExit(
                f"[domain] {norm_path} has {key}.method={method!r}, expected "
                f"'linear'. This looks like the asinh dataset. Regenerate with "
                f"gen_data_linear.py, or point --data-dir at that output.")
    # Same domain, but possibly a different anchor -- which silently rescales
    # every flux. Compare against the normalization the model was trained under.
    ck_norm = ck["dataset_norm"]
    for key in ("observed", "ideal"):
        for field in ("lo", "hi"):
            a, b_ = float(ds[key][field]), float(ck_norm[key][field])
            if abs(a - b_) > 1e-6 * max(abs(b_), 1.0):
                raise SystemExit(
                    f"[domain] {norm_path} {key}.{field}={a!r} but the "
                    f"checkpoint was trained with {b_!r}. Different anchor or "
                    f"different source image -- fluxes would be rescaled by "
                    f"{a / b_ if b_ else float('nan'):.4g}.")
    print(f"[domain] linear checkpoint + linear dataset, normalizations match")


def report_scale(sigmas, ideal_norm, args, rho):
    """Print what sigma and t MEAN in flux here. Read this before tuning.

    sigma_z is in normalized units and the anchor sets what those are worth, so
    the same lam/rho that was tuned in the asinh domain lands somewhere
    completely different. This block makes that visible instead of leaving it
    to be discovered from bad photometry.
    """
    unit = ideal_norm.p["hi"] - ideal_norm.p["lo"]     # flux per normalized unit
    sigma_z = float(np.sqrt(max(args.lam, 1e-12) / max(rho, 1e-12)))
    t0 = t_for_sigma(sigmas, sigma_z, args.t_max, args.t_min)
    print(f"[scale] 1 normalized unit = {unit:.6g} flux")
    print(f"[scale] sigma_z = sqrt(lam/rho) = {sigma_z:.6g} normalized "
          f"= {sigma_z * unit:.6g} flux  -> t={t0} "
          f"(t_min={args.t_min}, t_max={args.t_max})")
    print(f"[scale] schedule floor sigma(t=0) = {float(sigmas[0]):.6g} "
          f"normalized = {float(sigmas[0]) * unit:.6g} flux -- the prior cannot "
          f"be called below this")
    print("[scale]   t:  " + "  ".join(f"{t}={float(sigmas[t]) * unit:.4g}"
                                       for t in (1, 5, 25, 75) if t < len(sigmas)))
    if sigma_z < float(sigmas[0]):
        print(f"[scale] NOTE: sigma_z is BELOW the schedule floor, so t is "
              f"pinned at t_min={args.t_min} and lam/rho no longer select the "
              f"timestep at all. Tune --t-min/--t-max instead.")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default="/home/alex/noir_ml/global/ml-decon/"
                                     "checkpoints_cond_diffusion_linear_p100/best.pt")
    p.add_argument("--data-dir", type=Path,
                   default=Path("/home/alex/noir_ml/global/ml-decon/data/"
                                "m31bK50_linear_p100"))
    p.add_argument("--split", choices=["val", "train"], default="val")
    p.add_argument("--indices", default="0:16")
    p.add_argument("--psf-file", default="psf_50_true.fits")
    p.add_argument("--psf-sigma", type=float, default=None)

    p.add_argument("--iters", type=int, default=30,
                   help="ADMM outer iterations. Each costs --denoise-steps "
                        "model calls.")
    p.add_argument("--denoise-steps", type=int, default=8,
                   help="reverse-chain steps in the z-update. 1 reproduces the "
                        "one-step Tweedie behaviour and its sharpening ceiling; "
                        "8-20 is the useful range.")
    p.add_argument("--rho", type=float, default=1.0,
                   help="ADMM penalty. Large rho = trust the prior/split, "
                        "small rho = trust the data solve.")
    p.add_argument("--rho-scale", type=float, default=1.0,
                   help="multiply rho by this each outer iteration "
                        "(continuation; >1 tightens the split over the run)")
    p.add_argument("--lam", type=float, default=0.01,
                   help="prior weight. Enters ONLY through sigma = "
                        "sqrt(lam/rho). NOTE the asinh runs' tuned value does "
                        "NOT transfer: the same number is ~1.3e4 times more "
                        "flux in this domain. See the [scale] block.")
    p.add_argument("--t-max", type=int, default=75,
                   help="cap on the matched timestep; keep <= the "
                        "checkpoint's identity_t_max (100 here)")
    p.add_argument("--t-min", type=int, default=1,
                   help="FLOOR on the matched timestep. In this domain sigma_z "
                        "is usually below the schedule floor, so this is what "
                        "actually sets t.")
    p.add_argument("--eta", type=float, default=0.0,
                   help="DDIM stochasticity, in [0, 1]. 0 = deterministic "
                        "(measured best for photometry in the asinh runs), "
                        "1 = full ancestral.")
    p.add_argument("--eta-end", type=float, default=None,
                   help="anneal eta linearly from --eta to this over the outer "
                        "iterations (also in [0,1]). Default: constant.")
    p.add_argument("--avg-last", type=int, default=0,
                   help="average the final K z-iterates into the output "
                        "(Polyak averaging). The z-update is a STOCHASTIC, "
                        "non-contractive operator, so the iteration has no "
                        "fixed point -- it samples a neighbourhood. Only the "
                        "OUTPUT is averaged; the recursion is untouched.")
    p.add_argument("--renoise", action="store_true",
                   help="do a PROPER forward diffusion at the chain entry "
                        "instead of the deterministic rescale. Late in an ADMM "
                        "run z is much cleaner than sigma(t0), so the model "
                        "sees a too-clean input and does nothing. Beware in "
                        "this domain: the smallest injectable noise is "
                        "sigma(t=0) = 11.4 flux at the p100 anchor.")
    p.add_argument("--guidance", type=float, default=1.0,
                   help="classifier-free guidance. != 1 uses the null token "
                        "read from the checkpoint (-1.0 here), NOT zeros.")
    p.add_argument("--clamp-lo", type=float, default=0.0,
                   help="lower bound on the chain's x0 estimate, normalized "
                        "units. 0.0 = nonnegative flux.")
    p.add_argument("--clamp-hi", type=float, default=1.0,
                   help="upper bound, normalized units. 1.0 = the brightest "
                        "TRAIN pixel. Safe to raise here (the linear inverse "
                        "cannot overflow); it only bounds the training support.")
    p.add_argument("--no-clamp", action="store_true",
                   help="disable the x0 box entirely.")
    p.add_argument("--nonneg", action="store_true", default=False)
    p.add_argument("--weights", choices=["ema", "raw"], default="ema")
    p.add_argument("--net-float64", action="store_true", default=False,
                   help="also run the NETWORK's forward pass in float64. "
                        "Everything else (normalization, schedule, FFT solve, "
                        "ADMM state, chain arithmetic) is float64 "
                        "unconditionally. Costs ~3x runtime on CPU and cannot "
                        "make the weights more accurate -- eps is a learned "
                        "quantity carrying ~1e-2 error. Use it to VERIFY the "
                        "boundary is not the limiter, not as a default.")
    p.add_argument("--no-fits", dest="write_fits", action="store_false",
                   help="skip writing <out-dir>/fits/{recon,truth}/*.fits")
    p.add_argument("--n-show", type=int, default=6,
                   help="rows in patches.png. 0 or negative = ALL patches.")
    p.add_argument("--crop", type=int, default=4)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=Path, default=Path("admm_linear_out"))
    p.add_argument("--trace-chain", type=int, default=0, metavar="N",
                   help="record per-chain-step diagnostics for the first N "
                        "outer iterations and every --log-every-th one after, "
                        "into <out-dir>/chain_trace.csv. The column that "
                        "matters is dz0_rms: how far the chain's x0 estimate "
                        "moves per step. If it decays to ~0 the late steps are "
                        "dead and entry-only --renoise cannot reach them.")
    args = p.parse_args()

    for nm, v in (("--eta", args.eta), ("--eta-end", args.eta_end)):
        if v is not None and not (0.0 <= v <= 1.0):
            print(f"warning: {nm}={v} is outside [0, 1]. DDIM's eta is a "
                  f"fraction of the ancestral noise, not a gain, so this "
                  f"over-noises every step. Measured on the asinh model it is "
                  f"not structurally broken (0/19 deterministic steps zeroed at "
                  f"eta=1.0, 6/19 at eta=2.0), but prefer --t-max/--renoise and "
                  f"use --trace-chain to see which steps actually move.")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "config.json").write_text(json.dumps(
        {k: (str(v) if isinstance(v, Path) else v)
         for k, v in vars(args).items()}, indent=2, sort_keys=True))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    gen = torch.Generator(device=device).manual_seed(args.seed)

    DTYPE = torch.float64
    net_dtype = torch.float64 if args.net_float64 else torch.float32
    model, T, ck = load_checkpoint(args.ckpt, device, weights=args.weights,
                                   dtype=net_dtype)
    check_domain(ck, args.data_dir)
    # The null token is a property of the TRAINED model, never a CLI choice --
    # guessing it wrong silently turns the unconditional branch into a faint
    # conditional one. Older linear checkpoints predate the key; -1.0 is the
    # value train_conditional_diffusion_linear.py has always used.
    null_token = float(ck.get("null_token", -1.0))
    alpha_bar = cosine_alpha_bar(T, dtype=DTYPE).to(device)
    sigmas = sigma_of_t(alpha_bar)
    norms = ck["dataset_norm"] or json.loads(
        (args.data_dir / "norm.json").read_text())
    obs_norm, ideal_norm = TorchNorm(norms["observed"]), TorchNorm(norms["ideal"])
    has_null = float(ck.get("p_uncond") or 0.0) > 0.0
    clamp = None if args.no_clamp else (args.clamp_lo, args.clamp_hi)

    observed = np.load(args.data_dir / f"{args.split}_observed.npy")
    ideal = np.load(args.data_dir / f"{args.split}_ideal.npy")
    idx = parse_indices(args.indices, len(observed))
    y_z = torch.from_numpy(observed[idx]).to(DTYPE).to(device)
    b = obs_norm.inverse(y_z)                       # measurement, flux units
    truth = ideal_norm.inverse(
        torch.from_numpy(ideal[idx]).to(DTYPE).to(device))
    B, _, H, W = y_z.shape

    kernel = (gaussian_kernel(args.psf_sigma) if args.psf_sigma is not None
              else load_kernel(args.psf_file))
    K = make_otf(kernel, (H, W), device)
    K2 = (K.conj() * K).real
    Kb = K.conj() * torch.fft.rfft2(b)              # conj(K) B, precomputed

    print(f"[data] {args.split}: {len(idx)} patches")
    print(f"[psf]  {'gaussian %.2f' % args.psf_sigma if args.psf_sigma else args.psf_file}")
    print(f"[admm] iters={args.iters} denoise_steps={args.denoise_steps} "
          f"rho={args.rho} lam={args.lam} t_max={args.t_max} "
          f"null_token={null_token}")
    report_scale(sigmas, ideal_norm, args, float(args.rho))

    x = b.clone()
    z = b.clone()
    u = torch.zeros_like(b)
    rho = float(args.rho)
    bn = float(torch.linalg.vector_norm(b))
    truth_np = truth.cpu().numpy()[:, 0]
    peaks = find_peaks(truth_np)
    hist = {"data": [], "prim": [], "dual": [], "conc": []}
    z_acc, n_acc = None, 0
    chain_trace = []

    for k in range(args.iters):
        # ---- x-update: EXACT Fourier solve ----
        rhs = Kb + rho * torch.fft.rfft2(z - u)
        x = torch.fft.irfft2(rhs / (K2 + rho), s=(H, W))

        # ---- z-update: short conditional reverse chain ----
        sigma_z = float(np.sqrt(max(args.lam, 1e-12) / max(rho, 1e-12)))
        z_prev = z
        eta_k = (args.eta if args.eta_end is None
                 else args.eta + (args.eta_end - args.eta) * k / max(args.iters - 1, 1))
        tr = ([] if args.trace_chain and
              (k < args.trace_chain or k % max(args.log_every, 1) == 0)
              else None)
        z, t_used = diffusion_denoise(
            model, x + u, y_z, sigma_z, args.denoise_steps, alpha_bar, sigmas,
            ideal_norm, null_token, t_max=args.t_max, t_min=args.t_min,
            guidance=args.guidance, has_null=has_null, eta=eta_k,
            generator=gen, clamp=clamp, renoise=args.renoise, trace=tr)
        if tr is not None:
            for rec in tr:
                chain_trace.append({"iter": k, "eta": eta_k,
                                    "sigma_z": sigma_z, **rec})
        if args.nonneg:
            z = z.clamp(min=0.0)

        if args.avg_last > 0 and k >= args.iters - args.avg_last:
            z_acc = z.clone() if z_acc is None else z_acc + z
            n_acc += 1

        # ---- u-update ----
        u = u + x - z

        data_r = float(torch.linalg.vector_norm(
            torch.fft.irfft2(torch.fft.rfft2(z) * K, s=(H, W)) - b)) / max(bn, 1e-30)
        prim = float(torch.linalg.vector_norm(x - z))
        dual = float(rho * torch.linalg.vector_norm(z - z_prev))
        c = concentration(z.cpu().numpy()[:, 0], peaks)
        hist["data"].append(data_r); hist["prim"].append(prim)
        hist["dual"].append(dual); hist["conc"].append(c)
        if k % args.log_every == 0 or k == args.iters - 1:
            print(f"  it {k:3d}  t={t_used:3d} sigma={sigma_z:.4f}  "
                  f"||Az-b||/||b||={data_r:.4f}  prim={prim:.3e} "
                  f"dual={dual:.3e}  conc={c:.3f}  "
                  f"flux/truth={float(z.sum()/truth.sum()):.3f}", flush=True)
        rho *= args.rho_scale

    if n_acc:
        z = z_acc / n_acc
        print(f"[avg] output = mean of the final {n_acc} z-iterates")

    # ---- metrics ----
    c0 = args.crop
    crop = np.s_[c0:H - c0, c0:W - c0]
    z_np = z.cpu().numpy()
    b_np = b.cpu().numpy()
    rows = []
    for i2, kk in enumerate(idx):
        xf, tf = z_np[i2, 0][crop], truth_np[i2][crop]
        rows.append({"index": kk,
                     "flux_ratio": float(xf.sum() / max(tf.sum(), 1e-30)),
                     "peak_ratio": float(xf.max() / max(tf.max(), 1e-30)),
                     "rmse": float(np.sqrt(np.mean((xf - tf) ** 2)))})
    with open(args.out_dir / "metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader()
        w.writerows(rows)
    np.save(args.out_dir / f"{args.split}_recon.npy", z_np.astype(np.float64))
    np.savez(args.out_dir / "history.npz",
             **{k: np.asarray(v, np.float64) for k, v in hist.items()})

    if chain_trace:
        with open(args.out_dir / "chain_trace.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(chain_trace[0]))
            w.writeheader(); w.writerows(chain_trace)
        last_it = max(r["iter"] for r in chain_trace)
        tail = [r for r in chain_trace if r["iter"] == last_it]
        unit = ideal_norm.p["hi"] - ideal_norm.p["lo"]
        print(f"\n[chain] per-step movement at outer iter {last_it} "
              f"(eta={tail[0]['eta']:.2f}, t0={tail[0]['t']}):")
        # Reported in FLUX, not magnitudes: the old script's 14.475 mag/unit
        # was the asinh transform's bright-end derivative and is meaningless
        # for an affine map, where 1 normalized unit is a constant flux.
        print("   step    t   dz0_rms      flux   det_coef  noise_coef  clamp_hi%")
        for r in tail:
            dz = r["dz0_rms"]
            print(f"  {r['step']:5d} {r['t']:4d}  {dz:8.5f} {dz * unit:9.4g} "
                  f"  {r['det_coef']:8.4f}  {r['noise_coef']:9.4f}  "
                  f"{100 * r['clamp_frac_hi']:8.4f}")
        print(f"[chain] full trace -> {args.out_dir / 'chain_trace.csv'}")

    # ---- FITS, for the external photometry tools ----
    if args.write_fits:
        from astropy.io import fits as _fits
        for sub, arr in (("recon", z_np[:, 0]), ("truth", truth_np)):
            d = args.out_dir / "fits" / sub
            d.mkdir(parents=True, exist_ok=True)
            # DELETE stale patches first, or a re-run with fewer --indices
            # leaves the previous run's files for the photometry tools to glob.
            stale = sorted(d.glob("patch_*.fits"))
            for f in stale:
                f.unlink()
            if stale and len(stale) != arr.shape[0]:
                print(f"[fits] cleared {len(stale)} stale patch files in {d} "
                      f"(previous run had a different --indices)")
            for i in range(arr.shape[0]):
                _fits.writeto(d / f"patch_{i:02d}.fits",
                              arr[i].astype(np.float64), overwrite=True)
        print(f"[fits] wrote {args.out_dir}/fits/{{recon,truth}}/patch_*.fits "
              f"({B} patches each)")

    inner = np.s_[:, 16:H - 16, 16:W - 16]
    interior_rmse = float(np.sqrt(
        ((z_np[:, 0][inner] - truth_np[inner]) ** 2).mean()))
    print(f"\n[result] flux_ratio={np.mean([r['flux_ratio'] for r in rows]):.4f}"
          f"  rmse={np.mean([r['rmse'] for r in rows]):.4e}")
    print(f"[result] concentration={concentration(z_np[:, 0], peaks):.3f}"
          f"   (truth {concentration(truth_np, peaks):.3f})")
    print(f"[result] interior rmse={interior_rmse:.4f}")
    print(f"[result] pixels at the zero floor: {100*(z_np <= 0).mean():.2f}%   "
          f"(truth {100*(truth_np <= 0).mean():.2f}% -- MATCH this, do not "
          f"minimize it)")
    print("[note] to compare against the asinh solvers, score both through "
          "benchmark_eval.py at the TRUTH's threshold -- the numbers printed "
          "here use this script's own peak list and crop.")

    nshow = B if args.n_show <= 0 else min(B, args.n_show)
    fig, ax = plt.subplots(nshow, 3, figsize=(11, 3.6 * nshow), squeeze=False)
    for i2 in range(nshow):
        show(ax[i2, 0], b_np[i2, 0], f"observed (idx {idx[i2]})")
        show(ax[i2, 1], z_np[i2, 0],
             f"ADMM+diffusion (linear)  flux/truth={rows[i2]['flux_ratio']:.3f}")
        show(ax[i2, 2], truth_np[i2], "ideal (truth)")
    fig.tight_layout(); fig.savefig(args.out_dir / "patches.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].semilogy(hist["data"]); ax[0].set_title("||Az-b||/||b||", fontsize=9)
    ax[1].semilogy(hist["prim"], label="primal ||x-z||")
    ax[1].semilogy(hist["dual"], label="dual"); ax[1].legend(fontsize=8)
    ax[1].set_title("ADMM residuals", fontsize=9)
    ax[2].plot(hist["conc"])
    ax[2].axhline(concentration(truth_np, peaks), color="g", ls="--", lw=0.9,
                  label="truth")
    ax[2].legend(fontsize=8); ax[2].set_title("point-source concentration",
                                              fontsize=9)
    for a in ax:
        a.set_xlabel("ADMM iteration"); a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(args.out_dir / "convergence.png", dpi=130)
    plt.close(fig)
    print(f"Wrote {args.out_dir}/patches.png ({nshow} of {B} patches), "
          f"convergence.png, metrics.csv")


if __name__ == "__main__":
    main()
