#!/usr/bin/env python
"""
diffusion_crash_course.py -- a runnable, section-by-section tour of the
diffusion model in this repository: the theory, the code that implements it,
and the solver it eventually plugs into.

This is a TEACHING script. It computes everything it claims, on the real
checkpoints and the real patch data in ~/noir_ml, and prints the numbers so
you can check them. Nothing here is a mock-up.

    Run one section at a time (recommended the first time through -- each is
    self-contained, and they are meant to be read, not skimmed):
        python diffusion_crash_course.py --section 1
        python diffusion_crash_course.py --section 2
        ...

    Run everything (8-12 minutes on CPU; Section 4 trains a small model live
    and is over half of that -- shorten it with --train-steps 100):
        python diffusion_crash_course.py

    List the sections:
        python diffusion_crash_course.py --list

    Everything runs on CPU. There is no GPU on this machine and none is needed.

Figures are written to ./crash_course_out/ as PNGs.

THE ROAD MAP
------------
    1  The forward process       what "adding noise" actually means
    2  Tweedie + eps-prediction  why the network predicts noise, not images
    3  The network              ConditionalFlatCNN, block by block
    4  Training                 a real (tiny) training run you watch converge
    5  The reverse process      DDPM, DDIM, and what eta does
    6  One step is not enough   the single most expensive lesson in this repo
    7  Conditioning and CFG     why your conditional model beats every
                                unconditional one you tried
    8  Plug-and-play ADMM       the prior inside a solver: a miniature of
                                admm_diffusion_deconvolve.py

Files this course is about:
    train_conditional_diffusion.py  schedule, network, loss, training loop
    cond_denoiser.py                checkpoint -> denoiser wrapper
    cond_sample.py                  standalone reverse-chain sampling
    red_pnp_deconvolve.py           tweedie_chain(), the reusable DDIM chain
    admm_diffusion_deconvolve.py    the ADMM solver the prior plugs into
"""

import argparse
import json
import math
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# The real implementations. Every section below imports from the actual
# repository code rather than re-implementing it, so if you edit those files
# this course tracks the edit.
from train_conditional_diffusion import (
    ConditionalFlatCNN,
    cosine_alpha_bar,
    diffusion_loss,
    NpyPairDataset,
    model_from_checkpoint,
)
# The exact normalization the rest of the repo uses:
#   z = (asinh((flux - median)/beta) - lo_s) / (hi_s - lo_s)
# with SEPARATE parameters for the observed and ideal channels.
from red_pnp_deconvolve import TorchNorm

# ---------------------------------------------------------------------------
# Defaults: a checkpoint and the dataset it was actually trained on.
# (Verified pairing -- ckpt["data_dir"] points at this dataset.)
# ---------------------------------------------------------------------------
DEFAULT_CKPT = Path(
    "/home/alex/noir_ml/global/ml-decon/checkpoints_cond_m31f11_f475w/best.pt")
DEFAULT_DATA = Path(
    "/home/alex/noir_ml/global/ml-decon/data/m31f11_f475w")
OUTDIR = Path("crash_course_out")


# ---------------------------------------------------------------------------
# Presentation helpers
# ---------------------------------------------------------------------------

def head(n, title):
    print()
    print("=" * 78)
    print(f"  SECTION {n}.  {title}")
    print("=" * 78)


def say(text):
    """Print a wrapped prose block. Blank lines are preserved."""
    for para in textwrap.dedent(text).strip("\n").split("\n\n"):
        stripped = para.strip("\n")
        if stripped.lstrip().startswith(("    ", "\t")) or "  " in stripped[:4]:
            print(stripped)                       # pre-formatted: leave alone
        else:
            print(textwrap.fill(" ".join(stripped.split()), width=76))
        print()


def code(label, snippet):
    print(f"  --- {label} " + "-" * max(0, 68 - len(label)))
    for line in textwrap.dedent(snippet).strip("\n").split("\n"):
        print("  | " + line)
    print()


def savefig(fig, name):
    OUTDIR.mkdir(parents=True, exist_ok=True)
    path = OUTDIR / name
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"  [figure] {path}")


# ---------------------------------------------------------------------------
# Shared loading
# ---------------------------------------------------------------------------

def load_model(ckpt_path, device="cpu"):
    """Rebuild the trained network from a checkpoint -- this is exactly what
    cond_denoiser.ConditionalDenoiser.__init__ does, minus the transform."""
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = model_from_checkpoint(ck).to(device)
    # Prefer the EMA weights: they are the smoothed running average of the
    # training trajectory and are what every solver in this repo actually uses.
    model.load_state_dict(ck.get("ema_state") or ck["model_state"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, ck


def load_patches(data_dir, split="val", n=None):
    ideal = np.load(Path(data_dir) / f"{split}_ideal.npy", mmap_mode="r")
    obs = np.load(Path(data_dir) / f"{split}_observed.npy", mmap_mode="r")
    if n is not None:
        ideal, obs = np.array(ideal[:n]), np.array(obs[:n])
    return np.asarray(ideal), np.asarray(obs)


def load_norms(data_dir):
    """The observed and ideal channels have DIFFERENT asinh parameters. Mixing
    them up is the easiest mistake to make in this codebase -- the model's
    image channel lives in ideal-normalized space and its conditioning channel
    lives in observed-normalized space, and they are not the same coordinates."""
    n = json.loads((Path(data_dir) / "norm.json").read_text())
    return TorchNorm(n["observed"]), TorchNorm(n["ideal"])


def find_peaks(flux_img, n=10, sep=4, edge=3):
    """The n brightest well-separated sources, away from the border."""
    v = np.array(flux_img, dtype=np.float64, copy=True)
    H, W = v.shape
    out = []
    for _ in range(n):
        i, j = np.unravel_index(np.argmax(v), v.shape)
        if v[i, j] <= -1e8:
            break
        if edge <= i < H - edge and edge <= j < W - edge:
            out.append((int(i), int(j)))
        v[max(0, i - sep):i + sep + 1, max(0, j - sep):j + sep + 1] = -1e9
    return out


def sharpness(flux_img, peaks, box=3):
    """Encircled-energy concentration: at each source, the fraction of the
    (2*box+1)^2 box's flux that lands in the central pixel.

    Why not peak/mean? Because peak/mean is not comparable between the
    observed and ideal channels -- they have different normalizations, and in
    normalized units a blurry patch can score HIGHER than its own sharp truth.
    This measure is a ratio computed WITHIN one image in physical flux, so it
    is invariant to any per-image scaling, and it means something concrete: a
    perfect delta function scores 1.0, a broad PSF scores near 1/(2box+1)^2.

    Deconvolution should move it toward the truth's value and NOT past it.
    """
    vals = []
    for i, j in peaks:
        sub = np.asarray(flux_img)[i - box:i + box + 1, j - box:j + box + 1]
        tot = sub.sum()
        if tot > 0:
            vals.append(sub[box, box] / tot)
    return float(np.mean(vals)) if vals else float("nan")


class Ctx:
    """Model, normalizations, and the running example patch -- in every domain
    the tutorial needs it in."""

    def __init__(self, args):
        self.model, self.ck = load_model(args.ckpt)
        self.T = self.ck["diffusion"]["timesteps"]
        self.ab = cosine_alpha_bar(self.T)
        self.obs_norm, self.ideal_norm = load_norms(args.data)

        ideal, obs = load_patches(args.data, "val", 32)
        i = args.patch
        # x0 : the sharp truth, in IDEAL-normalized units (the model's image domain)
        self.x0 = torch.from_numpy(ideal[i:i + 1])
        # y  : the blurry observation, in OBSERVED-normalized units
        #      (the model's conditioning domain -- feed this to the y channel)
        self.y = torch.from_numpy(obs[i:i + 1])

        # Physical flux versions of both.
        self.x0_flux = self.ideal_norm.inverse(self.x0).float()
        self.y_flux = self.obs_norm.inverse(self.y).float()

        # The blurry image expressed in the model's IMAGE domain. This is the
        # correct starting point for a denoising chain -- NOT self.y, which is
        # in the conditioning channel's coordinates.
        self.y_as_ideal = self.ideal_norm.forward(self.y_flux).float()

        self.peaks = find_peaks(self.x0_flux.numpy()[0, 0])

    def flux(self, z):
        """Model image-domain tensor -> physical flux."""
        return self.ideal_norm.inverse(z).float()

    def report(self, z):
        """(sharpness, flux ratio vs truth) for a model-domain image."""
        f = self.flux(z).numpy()[0, 0]
        return (sharpness(f, self.peaks),
                float(f.sum() / self.x0_flux.numpy()[0, 0].sum()))


# ===========================================================================
# SECTION 1 -- The forward process
# ===========================================================================

def section_1(args):
    head(1, "The forward process: what 'adding noise' actually means")

    say("""
    A diffusion model is built on a fixed, hand-designed corruption process
    that has nothing to learn in it. You take a clean image x0 and define a
    family of increasingly noisy versions x_t for t = 0 ... T-1:

        x_t = sqrt(alpha_bar[t]) * x0  +  sqrt(1 - alpha_bar[t]) * eps,
        eps ~ N(0, I)

    That is the whole forward process. alpha_bar[t] is a scalar schedule
    running from ~1 (t=0, image untouched) down to ~0 (t=T-1, pure noise). The
    signal is SCALED DOWN by sqrt(alpha_bar) while noise of variance
    (1 - alpha_bar) is added, so the total variance stays ~1 throughout.

    Two things to notice, because both matter later:

    First, this is a CLOSED FORM. You never simulate a random walk step by
    step -- you jump straight to any t in one line. That is why training can
    sample a random t per example.

    Second, the scaling. x_t is not "x0 plus noise", it is "x0 shrunk, plus
    noise". If you divide it back out you get an equivalent statement:

        x_t / sqrt(alpha_bar) = x0 + sigma(t) * eps,
        sigma(t) = sqrt((1 - alpha_bar) / alpha_bar)

    sigma(t) is the noise level in the UNITS OF THE IMAGE. This is the number
    the solvers care about -- it is how they decide which t to call the model
    at. You will meet it again in Section 8 as sigma_of_t().
    """)

    code("train_conditional_diffusion.py:139 -- the schedule", """
        def cosine_alpha_bar(T, s=0.008, dtype=torch.float32):
            steps = torch.arange(T + 1, dtype=torch.float64)
            f = torch.cos(((steps / T) + s) / (1 + s) * math.pi / 2) ** 2
            alpha_bar = f / f[0]
            betas = (1 - (alpha_bar[1:] / alpha_bar[:-1])).clamp(1e-8, 0.999)
            return torch.cumprod(1.0 - betas, dim=0).to(dtype)
    """)

    say("""
    This is the cosine schedule (Nichol & Dhariwal 2021). The alternative --
    the original linear-beta schedule -- destroys the image too early: by the
    time you are a third of the way through, there is essentially no signal
    left, so two thirds of the timesteps teach the network nothing. The cosine
    version keeps information alive much longer.

    Note the float64: the schedule is always COMPUTED in double and only cast
    at the end. That comment in your code is not superstition -- a normalized
    -domain error is amplified by dmag/dz ~ 14.5 at the bright end of the
    asinh transform, so a 1e-7 rounding in the schedule is not automatically
    negligible downstream.
    """)

    T = 1000
    ab = cosine_alpha_bar(T, dtype=torch.float64)
    sigma = ((1 - ab) / ab).sqrt()

    print("  Cosine schedule, T = 1000:")
    print(f"    {'t':>6} {'alpha_bar':>12} {'sqrt(ab)':>10} {'sqrt(1-ab)':>11} "
          f"{'sigma(t)':>10}")
    for t in (0, 1, 5, 20, 50, 75, 100, 200, 400, 700, 999):
        print(f"    {t:6d} {ab[t]:12.6f} {ab[t].sqrt():10.4f} "
              f"{(1-ab[t]).sqrt():11.4f} {sigma[t]:10.4f}")
    print()

    say("""
    Read the sigma column. At t=5 the noise is 1.8% of the image scale; at
    t=75 it is 13%; at t=200 it is 34%; at t=700 the noise is 2x the surviving
    signal. At t=999 alpha_bar has underflowed to 0 and sigma diverges -- the
    signal is simply gone, which is the point of the last timestep. The PnP
    solvers in this repo run the denoiser at t <= ~75 almost always; the
    right-hand end of this table is used only when generating from scratch.

    That fact has a direct training consequence, and your trainer acts on it:
    --low-t-frac 0.25 redirects a quarter of every batch into t < 100, because
    uniform sampling would give the regime you actually deploy in only 10% of
    the gradient signal.
    """)

    # --- demonstrate on a real patch -------------------------------------
    ideal, obs = load_patches(args.data, "val", 16)
    x0 = torch.from_numpy(ideal[args.patch:args.patch + 1])

    ts = [0, 5, 20, 75, 200, 500, 999]
    torch.manual_seed(0)
    eps = torch.randn_like(x0)

    print(f"  Real patch #{args.patch} from {Path(args.data).name}, "
          f"forward-diffused with a FIXED eps:")
    print(f"    {'t':>6} {'std(x_t)':>10} {'signal':>9} {'noise':>9} "
          f"{'corr(x_t,x0)':>13}")
    fig, axes = plt.subplots(1, len(ts) + 1, figsize=(2.0 * (len(ts) + 1), 2.4))
    axes[0].imshow(x0[0, 0], cmap="magma"); axes[0].set_title("x0 (truth)", fontsize=9)
    axes[0].axis("off")
    for i, t in enumerate(ts):
        a = ab[t].float()
        xt = a.sqrt() * x0 + (1 - a).sqrt() * eps
        c = np.corrcoef(xt.numpy().ravel(), x0.numpy().ravel())[0, 1]
        print(f"    {t:6d} {float(xt.std()):10.4f} {float(a.sqrt()):9.4f} "
              f"{float((1-a).sqrt()):9.4f} {c:13.4f}")
        axes[i + 1].imshow(xt[0, 0], cmap="magma")
        axes[i + 1].set_title(f"t={t}\nsig={float(sigma[t]):.2f}", fontsize=9)
        axes[i + 1].axis("off")
    print()
    fig.suptitle("Section 1: the forward process on a real patch", fontsize=11)
    savefig(fig, "s1_forward_process.png")

    # --- schedule plot ----------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    ax[0].plot(ab.numpy(), label=r"$\bar\alpha_t$")
    ax[0].plot((1 - ab).numpy(), label=r"$1-\bar\alpha_t$")
    ax[0].set_xlabel("t"); ax[0].set_title("cosine schedule"); ax[0].legend()
    ax[1].semilogy(sigma.numpy())
    ax[1].axhline(1.0, ls=":", c="k", lw=0.8)
    ax[1].axvspan(0, 100, color="C2", alpha=0.15)
    ax[1].text(110, 3, "the PnP solvers\nlive in here", fontsize=9, color="C2")
    ax[1].set_xlabel("t"); ax[1].set_ylabel(r"$\sigma(t)$ (image units)")
    ax[1].set_title(r"$\sigma(t)=\sqrt{(1-\bar\alpha_t)/\bar\alpha_t}$")
    savefig(fig, "s1_schedule.png")

    say("""
    TAKEAWAY. The forward process is fixed arithmetic with one design choice
    (the schedule) and one derived quantity that the rest of the system is
    organised around (sigma(t), the noise level in image units).
    """)


# ===========================================================================
# SECTION 2 -- Tweedie and eps-prediction
# ===========================================================================

def section_2(args):
    head(2, "Tweedie and eps-prediction: why the network predicts noise")

    say("""
    We want to REVERSE the corruption. The natural thing to ask a network for
    is x0 given x_t. Diffusion models instead ask for eps -- the noise that
    was added -- and recover x0 by algebra. Rearranging the forward equation:

        x0_hat = (x_t - sqrt(1 - alpha_bar) * eps_hat) / sqrt(alpha_bar)

    This is exact when eps_hat is the true eps, and it is EVERYWHERE in this
    codebase. Find it at cond_denoiser.py:167, red_pnp_deconvolve.py (inside
    tweedie_chain), cond_sample.py -- the same line every time.

    Why predict eps rather than x0 directly? Because the loss then has uniform
    difficulty across t. eps is always unit-variance white noise no matter
    what t is, so MSE against it is a well-scaled target at every timestep.
    Predicting x0 directly means the target's difficulty varies wildly: at
    t=999 it is nearly impossible, at t=0 it is nearly free, and a single MSE
    would be dominated by whichever end has more variance.

    The deeper name for this is TWEEDIE'S FORMULA. For a Gaussian-corrupted
    observation, the posterior mean of the clean signal is the observation
    plus the variance times the score:

        E[x0 | x_t] = (x_t + (1 - alpha_bar) * score) / sqrt(alpha_bar),
        score = grad_x log p(x_t) = -eps_hat / sqrt(1 - alpha_bar)

    Substitute and you get exactly the x0_hat line above. So a trained
    eps-predictor IS a score model, up to the factor -sqrt(1 - alpha_bar).
    That equivalence is the licence for everything in Sections 6-8: it lets
    you drop the network into an optimization problem as a prior term rather
    than only using it as a generator.

    ONE CONSEQUENCE YOU SHOULD INTERNALIZE NOW. x0_hat is a POSTERIOR MEAN. A
    mean is a blurry, hedged, average-over-possibilities answer. It is not a
    sample from the prior and it is not a sharp image. At small t the
    posterior is extremely tight, so E[x0|x_t] is very nearly x_t itself --
    the single step does almost nothing. That is Section 6, and it cost this
    project real time to discover.
    """)

    code("cond_denoiser.py:141-168 -- the whole denoiser, in full", """
        def denoise(self, x_flux, t, y_flux=None, add_noise=True, seed=None):
            z = self.to_z(x)                       # into the model's domain
            y_z = zeros if y_flux is None else self.to_z(y / flux_ratio)
            ab = self.alpha_bar[t]
            if add_noise:                          # forward-diffuse to level t
                z_t = ab.sqrt() * z + (1 - ab).sqrt() * torch.randn_like(z)
            eps_hat = self.model(z_t, y_z, tt)     # <- the only learned part
            z0 = (z_t - (1 - ab).sqrt() * eps_hat) / ab.sqrt()   # Tweedie
            return self.to_flux(z0)
    """)

    say("""
    Everything except one line is bookkeeping. The learned content of a
    diffusion model is a single function eps_theta(x_t, y, t).

    Let us verify the algebra is exact, then see what happens with a real
    (imperfect) network in place of the true eps.
    """)

    ctx = Ctx(args)
    ab = cosine_alpha_bar(1000, dtype=torch.float64)
    x0 = ctx.x0.double()
    y = ctx.y.double()

    torch.manual_seed(0)
    eps = torch.randn_like(x0)
    print("  (a) With the TRUE eps, the inversion is exact to machine precision:")
    for t in (5, 75, 500):
        a = ab[t]
        xt = a.sqrt() * x0 + (1 - a).sqrt() * eps
        x0_rec = (xt - (1 - a).sqrt() * eps) / a.sqrt()
        err = float((x0_rec - x0).abs().max())
        print(f"      t={t:4d}   max|x0_hat - x0| = {err:.3e}")
    print()

    model_d = ctx.model.double()
    s_tru, _ = ctx.report(ctx.x0)
    print("  (b) With the TRAINED network's eps_hat -- a real, imperfect estimate.")
    print("      'rel err' is ||x0_hat - x0|| / ||x0|| in the model's domain;")
    print("      'sharp' is encircled-energy concentration measured in FLUX")
    print(f"      at the {len(ctx.peaks)} brightest truth sources "
          f"(truth = {s_tru:.4f}).")
    print()
    print(f"      {'t':>5} {'sigma(t)':>9} {'eps MSE':>9} {'rel err':>9} "
          f"{'predicted':>10} {'sharp':>8} {'flux ratio':>11}")
    with torch.no_grad():
        for t in (1, 5, 20, 75, 200, 500):
            a = ab[t]
            xt = a.sqrt() * x0 + (1 - a).sqrt() * eps
            tt = torch.full((1,), t, dtype=torch.long)
            eh = model_d(xt, y, tt)
            x0h = (xt - (1 - a).sqrt() * eh) / a.sqrt()
            sig = float(((1 - a) / a).sqrt())
            mse = float(F.mse_loss(eh, eps))
            rel = float((x0h - x0).norm() / x0.norm())
            # x0_hat - x0 = -sigma(t) * (eps_hat - eps), exactly.
            pred = sig * float((eh - eps).norm() / x0.norm())
            sh, fr = ctx.report(x0h.float())
            print(f"      {t:5d} {sig:9.4f} {mse:9.4f} {rel:9.4f} "
                  f"{pred:10.4f} {sh:8.4f} {fr:11.3f}")
    print()

    say("""
    Read 'eps MSE' against the untrained baseline of 1.0 (an untrained network
    outputs ~0, and E||eps||^2 = 1). Anything well below 1.0 means the network
    is genuinely predicting the noise.

    Now notice that 'eps MSE' and 'rel err' move in OPPOSITE directions. The
    network is WORST at predicting eps at small t (0.88 at t=1, near the
    useless baseline) and best at large t -- yet the recovered image is most
    accurate at small t and least at large t.

    This is not a paradox, it is the Tweedie formula. Subtract the two
    expressions for x0_hat and x0 and everything cancels except:

        x0_hat - x0 = -sigma(t) * (eps_hat - eps)

    The eps error is multiplied by sigma(t). At t=1, sigma is 0.009, so even a
    nearly-worthless eps estimate leaves the image almost untouched. At t=500,
    sigma is 1.0 and every bit of eps error lands on the image at full weight.
    The 'predicted' column is the right-hand side of that identity computed
    directly -- it reproduces 'rel err' to the digit, which is your numerical
    proof that the algebra above is what the code is doing.

    There is a lesson in this for reading training curves: a low eps loss at
    high t is cheap and means little, while the expensive, image-critical
    accuracy lives at low t where the loss looks worst. That asymmetry is the
    entire justification for --low-t-frac.

    Now look at 'sharp' -- the sharpness of the recovered estimate. At small t
    it just tracks the truth, because there was nothing to fix: we handed the
    network a barely-corrupted TRUTH and it handed it back. That is the single
    Tweedie step behaving as an identity, and it is the seed of Section 6.

    THE LOSS. With eps-prediction the training objective is one line:
    """)

    code("train_conditional_diffusion.py:363-369 -- the loss, stripped", """
        t   = torch.randint(0, T, (bsz,))            # random timestep per sample
        ab  = alpha_bar[t][:, None, None, None]
        eps = torch.randn_like(sharp)
        x_t = ab.sqrt() * sharp + (1 - ab).sqrt() * eps      # forward process
        eps_pred = model(x_t, blurry, t)                     # the network
        return F.mse_loss(eps_pred, eps)                     # that's it
    """)

    say("""
    Five lines. There is no adversarial game, no variational bound to babysit,
    no likelihood to evaluate. This simplicity is the main practical reason
    diffusion models displaced GANs.

    The rest of your diffusion_loss() -- p_uncond, identity_frac, low_t_frac
    -- are all modifications of WHICH (t, eps, conditioning) triples get
    sampled, not of the objective itself. Section 4 shows what each does.
    """)


# ===========================================================================
# SECTION 3 -- The network
# ===========================================================================

def section_3(args):
    head(3, "The network: ConditionalFlatCNN, block by block")

    say("""
    Now the only learned piece: eps_theta(x_t, y, t). It must take a noisy
    image, a conditioning image, and a scalar timestep, and return a noise
    estimate the same shape as the input.

    Most diffusion models use a U-Net. Yours deliberately does not, and the
    reason is domain-specific and correct: a U-Net's encoder/decoder pyramid
    exists to exploit multi-scale structure, and downsampling is how it does
    that. Star fields have almost no multi-scale structure -- they are point
    sources with sub-pixel autocorrelation and a nearly flat power spectrum --
    and downsampling would destroy exactly the point-source statistics you are
    trying to preserve.

    So instead: a DnCNN-style FLAT stack. Same resolution throughout, depth
    from a dilation pyramid.
    """)

    code("train_conditional_diffusion.py:222-257 -- the architecture", """
        DILATIONS = (1, 2, 3, 4, 4, 3, 2, 1)

        self.head   = nn.Conv2d(2, channels, 3, padding=1)   # 2 in-channels!
        self.blocks = [FiLMConvBlock(channels, d, t_dim) for d in DILATIONS]
        self.tail   = nn.Conv2d(channels, 1, 3, padding=1)
        nn.init.zeros_(self.tail.weight); nn.init.zeros_(self.tail.bias)

        def forward(self, x_t, y_cond, t):
            t_emb = self.t_embed(t)                          # sinusoidal -> MLP
            h = self.head(torch.cat([x_t, y_cond], dim=1))   # stack the pair
            for block in self.blocks:
                h = block(h, t_emb)
            return self.tail(h)
    """)

    ctx = Ctx(args)
    model, ck = ctx.model, ctx.ck
    n_params = sum(p.numel() for p in model.parameters())

    dil = ConditionalFlatCNN.DILATIONS
    rf_blocks = 1 + 2 * sum(dil)          # the dilated stack alone
    rf_full = rf_blocks + 2 + 2           # + head 3x3 + tail 3x3
    print(f"  Loaded: {args.ckpt.name}  (epoch {ck.get('epoch')})")
    print(f"  Parameters : {n_params/1e6:.2f} M   "
          f"(a small model -- Stable Diffusion's U-Net is ~860M)")
    print(f"  Dilations  : {dil}   (sum {sum(dil)})")
    print(f"  Receptive field: {rf_blocks} px counting the dilated blocks only "
          f"(each dilation-d 3x3 conv adds 2d);")
    print(f"                   {rf_full} px counting the head and tail 3x3s too.")
    print(f"  The docstrings in train_conditional_diffusion.py say '41-pixel',")
    print(f"  i.e. the blocks-only number. Either way it is a large fraction of")
    print(f"  a 64px patch, which is the design intent: a star's wings must fit.")
    print()

    say("""
    THE FOUR MOVING PARTS.

    (1) TWO INPUT CHANNELS. head is Conv2d(2, C) -- the noisy image x_t and
    the blurry observation y are stacked and fed in together. y is NEVER
    noised; it is a clean, fixed conditioning signal at every timestep. This
    single design choice is what makes the model a posterior model p(sharp |
    blurry) rather than a prior p(sharp), and Section 7 shows it is the thing
    that makes the whole approach work on your data.

    THE TRAP HIDING IN THAT SENTENCE. The two channels are NOT in the same
    coordinates. norm.json stores separate asinh parameters for the observed
    and ideal arrays, so channel 0 (the image) lives in ideal-normalized units
    and channel 1 (the conditioning) lives in observed-normalized units. They
    look interchangeable -- both are 64x64 floats in roughly [0,1] -- and they
    are not. Measured on this patch:
    """)

    x0n = float(ctx.x0.mean())
    yn = float(ctx.y.mean())
    y_as_i = float(ctx.y_as_ideal.mean())
    print(f"    mean of the truth,    ideal-normalized      {x0n:.4f}")
    print(f"    mean of the blurry,   observed-normalized   {yn:.4f}   "
          f"<- goes in channel 1")
    print(f"    mean of the blurry,   IDEAL-normalized      {y_as_i:.4f}   "
          f"<- the channel-0 equivalent")
    print(f"    total flux ratio blurry/truth (in FLUX)     "
          f"{float(ctx.y_flux.sum()/ctx.x0_flux.sum()):.4f}   "
          f"<- a PSF conserves flux")
    print()

    say("""
    That last line is the useful sanity check: in PHYSICAL FLUX the blur
    conserves total flux to 4 decimal places, exactly as a normalized PSF
    must. In normalized units it does not, because asinh is nonlinear. This is
    why Section 8's solver carries the linear forward model in flux and
    crosses into normalized space only to call the prior -- and why every
    number this course reports as "flux ratio" or "sharpness" is computed
    after inverting the normalization.

    (2) TIMESTEP EMBEDDING. The network needs to know how noisy its input is
    -- t=5 and t=500 demand completely different behaviour from the same
    weights. t is turned into a vector by sinusoidal features (the same
    positional encoding as a transformer) and then an MLP.

    (3) FiLM MODULATION. That t-vector is injected by predicting a per-channel
    scale and shift: h -> h * (1 + gamma) + beta. Note the zero-init on the
    FiLM layer -- at step 0 gamma = beta = 0, so modulation starts as the
    identity and the network learns to use t rather than being disrupted by it.

    (4) ZERO-INIT TAIL. tail is zero-initialized, so an untrained model
    predicts eps = 0 exactly. Combined with the residual connections, training
    starts from a well-defined, non-destructive state.
    """)

    code("train_conditional_diffusion.py:215-219 -- one block", """
        def forward(self, x, t_emb):
            h = self.norm(self.conv(x))
            gamma, beta = self.film(t_emb).chunk(2, dim=-1)
            h = h * (1 + gamma[..., None, None]) + beta[..., None, None]
            return F.silu(h) + x          # residual
    """)

    # --- live shape trace -------------------------------------------------
    x = torch.randn(1, 1, 64, 64)
    y = torch.randn(1, 1, 64, 64)
    t = torch.tensor([75])
    acts = []
    hooks = [b.register_forward_hook(
        lambda m, i, o, k=k: acts.append((k, tuple(o.shape), float(o.std()))))
        for k, b in enumerate(model.blocks)]
    with torch.no_grad():
        te = model.t_embed(t)
        out = model(x, y, t)
    for h in hooks:
        h.remove()

    print("  Live forward pass, shapes and activation scales:")
    print(f"    input x_t        {tuple(x.shape)}")
    print(f"    input y_cond     {tuple(y.shape)}")
    print(f"    t embedding      {tuple(te.shape)}   "
          f"(t={int(t)} -> a {te.shape[-1]}-vector)")
    for k, shape, std in acts:
        print(f"    block {k} (dil {dil[k]})  {shape}   std={std:.4f}")
    print(f"    output eps_hat   {tuple(out.shape)}")
    print()

    # --- the GroupNorm scale problem, measured live ----------------------
    say("""
    A REAL PROBLEM IN THIS ARCHITECTURE, measured live.

    FiLMConvBlock defaults to GroupNorm(8, C), which normalizes each sample
    over (C/8, H, W). That is standard practice for image models, and for
    astronomy it is actively harmful, because it DIVIDES OUT ABSOLUTE SCALE --
    and absolute scale is your photometry. Watch:
    """)

    probe = {}
    def mk_hook(name):
        def h(m, i, o):
            probe.setdefault(name, []).append(float(o.std()))
        return h
    h1 = model.blocks[0].norm.register_forward_hook(mk_hook("norm_out"))
    h2 = model.blocks[0].conv.register_forward_hook(mk_hook("conv_out"))
    with torch.no_grad():
        base = model(x, y, t)
        scaled = model(4.0 * x, 4.0 * y, t)
    h1.remove(); h2.remove()

    print(f"    {'quantity':<36} {'x1 input':>10} {'x4 input':>10} {'ratio':>8}")
    for name in ("conv_out", "norm_out"):
        a, b = probe[name]
        label = f"std at blocks.0.{name}"
        print(f"    {label:<36} {a:10.4f} {b:10.4f} {b/a:8.3f}")
    r = float(scaled.std() / base.std())
    print(f"    {'std of the network OUTPUT':<36} {float(base.std()):10.4f} "
          f"{float(scaled.std()):10.4f} {r:8.3f}")
    print()
    print(f"    A 4x brighter input should give a 4x response. It gives "
          f"{r:.2f}x.")
    print()

    say("""
    The scale information arrives at block 0's norm intact and leaves it
    flattened. What survives past that point only gets through via the
    residual skip. Your diag_scale_invariance.py measured the same thing (3.74
    in, ~1.0 out) and the trainer grew a --norm none flag because of it.

    GroupNorm has a second cost here: it makes behaviour depend on H and W,
    because the statistics are computed over the spatial extent. The same
    patch run alone versus as a quadrant of a 128x128 mosaic differs by ~3.7%
    in the central region -- so an otherwise fully-convolutional network fails
    to reproduce its patch results on a full frame. If you retrain anything,
    --norm none is the flag.
    """)


# ===========================================================================
# SECTION 4 -- Training
# ===========================================================================

def section_4(args):
    head(4, "Training: a real (tiny) run you watch converge")

    say("""
    The training loop is unremarkable, which is the point:

        for each batch of (sharp, blurry) pairs:
            sample t ~ Uniform[0, T), eps ~ N(0, I)
            x_t = sqrt(ab[t]) * sharp + sqrt(1-ab[t]) * eps
            loss = MSE(model(x_t, blurry, t), eps)
            backprop, clip grad norm to 1.0, AdamW step, EMA update

    What IS worth understanding is the three sampling modifications your
    trainer adds, because each was a response to a measured failure.

    p_uncond = 0.15 -- CLASSIFIER-FREE GUIDANCE. 15% of samples have their
    conditioning channel replaced by all zeros (the "null token"). The same
    weights then learn both eps(x_t, y, t) (posterior) and eps(x_t, 0, t)
    (genuine prior). You need the second one if you want to use the model as a
    prior NEXT TO an explicit ||y - Ax||^2 data term -- otherwise the
    likelihood is counted twice. All-zeros is a safe null token here because a
    real blurry patch is never identically zero.

    identity_frac = 0.15 -- THE FIXED-POINT TERM. 15% of samples get ZERO
    noise, so x_t = sqrt(ab)*sharp and the correct answer is eps = 0 exactly.
    This teaches D(x, y) ~ x on already-sharp input. Why it matters: the RED
    gradient is (x - D(x)). If the denoiser is not a fixed point on the sharp
    manifold, RED pulls you AWAY from the truth even when x is already
    correct, and no choice of lambda can fix a bias baked into the weights.
    Measured on a checkpoint trained WITHOUT this term: the denoiser removed
    8-32% of the flux from a true sharp patch at t=5..50.

    low_t_frac = 0.25 -- LOW-t OVERSAMPLING. Uniform t gives t < 100 only 10%
    of the gradient. The PnP prox only ever runs at t <= ~75. Redirect a
    quarter of each batch there.

    All three are visible in the t-histogram below.
    """)

    T = 1000
    ab = cosine_alpha_bar(T)
    dev = torch.device("cpu")

    # --- what the samplers do to the t distribution ---------------------
    def sample_ts(n, low_t_frac, identity_frac, tmax=100):
        t = torch.randint(0, T, (n,))
        low = torch.rand(n) < low_t_frac
        t = torch.where(low, torch.randint(0, tmax, (n,)), t)
        idm = torch.rand(n) < identity_frac
        t = torch.where(idm, torch.randint(0, tmax, (n,)), t)
        return t.numpy(), idm.numpy()

    t_uni, _ = sample_ts(200000, 0.0, 0.0)
    t_yours, idm = sample_ts(200000, 0.25, 0.15)
    print("  Fraction of training draws landing at t < 100:")
    print(f"    uniform sampling      : {(t_uni < 100).mean():.3f}")
    print(f"    your trainer's default: {(t_yours < 100).mean():.3f}   "
          f"({(t_yours < 100).mean() / (t_uni < 100).mean():.1f}x more)")
    print(f"    of which zero-noise (identity) draws: {idm.mean():.3f}")
    print()

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
    ax[0].hist(t_uni, bins=100, alpha=0.6, label="uniform")
    ax[0].hist(t_yours, bins=100, alpha=0.6, label="low_t 0.25 + identity 0.15")
    ax[0].set_xlabel("t"); ax[0].set_ylabel("count"); ax[0].legend(fontsize=8)
    ax[0].set_title("where the gradient signal goes")
    ax[1].hist(t_yours[t_yours < 150], bins=75)
    ax[1].axvline(75, ls=":", c="r")
    ax[1].text(78, ax[1].get_ylim()[1] * 0.8, "the PnP prox\nlives at t<=75",
               fontsize=8, color="r")
    ax[1].set_xlabel("t"); ax[1].set_title("zoom: t < 150")
    savefig(fig, "s4_timestep_sampling.png")

    # --- an actual training run ------------------------------------------
    say(f"""
    NOW A REAL RUN. We train a small model ({args.train_channels} channels
    instead of 64) from scratch on {args.train_n} real patch pairs for
    {args.train_steps} steps. This is far too little to be useful as a prior,
    but it is enough to watch the loss do the right thing.

    What to watch: an untrained model predicts eps = 0 (the tail is
    zero-init'd), and E||eps - 0||^2 = 1, so the loss STARTS AT ~1.0. Any
    sustained value below 1.0 means real learning. The per-step training loss
    is noisy because it redraws t every step -- easy high-t and hard low-t
    subproblems mixed together -- so we also report a FIXED-eps, FIXED-t
    evaluation, which is the number that is actually comparable across steps.
    This is the same idea as your --overfit-one-batch check.
    """)

    ideal, obs = load_patches(args.data, "train", args.train_n)
    ds = NpyPairDataset(obs, ideal, augment=True)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=args.train_bs, shuffle=True, drop_last=True)

    torch.manual_seed(1234)
    small = ConditionalFlatCNN(channels=args.train_channels, norm="none")
    opt = torch.optim.AdamW(small.parameters(), lr=3e-4, weight_decay=1e-5)
    print(f"  Model: {sum(p.numel() for p in small.parameters())/1e6:.2f}M "
          f"params, norm=none")

    ev_sharp, ev_blur = next(iter(loader))
    gen = torch.Generator().manual_seed(0)
    ev_eps = torch.randn(ev_sharp.shape, generator=gen)
    ev_ts = [50, 250, 500, 750, 950]

    @torch.no_grad()
    def fixed_eval():
        small.eval()
        out = []
        for ti in ev_ts:
            tt = torch.full((ev_sharp.shape[0],), ti, dtype=torch.long)
            a = ab[tt][:, None, None, None]
            xt = a.sqrt() * ev_sharp + (1 - a).sqrt() * ev_eps
            out.append(float(F.mse_loss(small(xt, ev_blur, tt), ev_eps)))
        small.train()
        return float(np.mean(out)), out

    m0, per0 = fixed_eval()
    print(f"  Before any training: fixed-eval = {m0:.4f} "
          f"(theory says 1.0 -- zero-init tail)")
    print()
    print(f"    {'step':>6} {'train(ema)':>11} {'fixed-eval':>11}   "
          + "  ".join(f"t={t}" for t in ev_ts))

    small.train()
    running, step, t0 = None, 0, time.time()
    hist_steps, hist_eval = [0], [m0]
    while step < args.train_steps:
        for sharp, blurry in loader:
            if step >= args.train_steps:
                break
            opt.zero_grad()
            loss = diffusion_loss(small, sharp, blurry, ab, dev,
                                  p_uncond=0.15, identity_frac=0.15,
                                  low_t_frac=0.25)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(small.parameters(), 1.0)
            opt.step()
            running = (loss.item() if running is None
                       else 0.95 * running + 0.05 * loss.item())
            step += 1
            if step % max(args.train_steps // 8, 1) == 0:
                m, per = fixed_eval()
                hist_steps.append(step); hist_eval.append(m)
                print(f"    {step:6d} {running:11.4f} {m:11.4f}   "
                      + "  ".join(f"{v:.3f}" for v in per))
    print(f"\n  ({time.time()-t0:.0f}s on CPU)")
    print()

    say("""
    The loss falls below 1.0 and keeps going. That is all "it is training"
    means for a diffusion model -- there is no other signal to read.

    Look at the per-t breakdown. The HIGH-t columns fall first and furthest:
    at t=950 the input is nearly pure noise, so predicting eps is close to
    "return your own input", which is trivially learnable. The LOW-t columns
    fall last and least. Low t is where you must resolve a point source peak
    against faint noise -- the hardest regime, and precisely the one the
    solvers run in. Hence --low-t-frac.
    """)

    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(hist_steps, hist_eval, "o-")
    ax.axhline(1.0, ls=":", c="k", label="untrained baseline (=1.0)")
    ax.set_xlabel("step"); ax.set_ylabel("fixed-eval eps MSE")
    ax.set_title("Section 4: a real training run"); ax.legend(fontsize=8)
    savefig(fig, "s4_training_curve.png")

    say("""
    ONE MORE THING: EMA. Every step also updates an exponential moving average
    of the weights (decay 0.999). Every solver in this repo loads 'ema_state',
    not 'model_state'. The EMA weights are a smoothed point on the training
    trajectory and are reliably better for sampling -- this is universal
    practice in diffusion, not a quirk of your setup.
    """)


# ===========================================================================
# SECTION 5 -- The reverse process
# ===========================================================================

def section_5(args):
    head(5, "The reverse process: DDPM, DDIM, and what eta does")

    say("""
    Training gave us eps_theta. Generation walks the forward process backward:
    start from noise at t = T-1 and step down to t = 0, using the network at
    each step to estimate where the clean image is.

    Each reverse step is two moves:

        1. ESTIMATE  x0_hat = (x_t - sqrt(1-ab_t) eps_hat) / sqrt(ab_t)
        2. RE-NOISE  x_next = sqrt(ab_next) x0_hat
                              + sqrt(1 - ab_next - s^2) eps_hat
                              + s * fresh_noise

    Step 1 is Tweedie from Section 2. Step 2 puts the estimate back onto the
    noise level of the next timestep. Everything interesting is in s:

        s = eta * sqrt((1 - ab_next)/(1 - ab_t)) * sqrt(1 - ab_t/ab_next)

    eta = 0  ->  s = 0. Fully DETERMINISTIC. This is DDIM. Same starting
                 noise always gives the same output. It also lets you SKIP
                 timesteps -- run 20 steps instead of 1000 -- because the
                 update no longer has to match a specific Markov chain.
    eta = 1  ->  recovers the original ancestral DDPM sampler. Stochastic;
                 different draws give different posterior samples.

    Skipping is why sampling is affordable at all. The grid in your code is
    just np.linspace(0, t0, n_steps) reversed.
    """)

    code("cond_denoiser.py:111-137 -- the reverse chain, complete", """
        grid = np.unique(np.linspace(0, T-1, steps).astype(int))[::-1]
        z = torch.randn_like(y_z)                       # start from pure noise
        for i, t_cur in enumerate(grid):
            t_next = grid[i+1] if i+1 < len(grid) else -1
            ab_t = alpha_bar[t_cur]
            eps  = model(z, y_z, t_cur)
            if guidance > 0:                            # classifier-free guid.
                eps_u = model(z, null, t_cur)
                eps   = eps_u + guidance * (eps - eps_u)
            z0 = (z - (1-ab_t).sqrt() * eps) / ab_t.sqrt()      # Tweedie
            z0 = z0.clamp(-2.0, 4.0)                    # asinh sanity clamp
            if t_next < 0:
                z = z0; break
            ab_n  = alpha_bar[t_next]
            sigma = eta * ((1-ab_n)/(1-ab_t)).sqrt() * (1 - ab_t/ab_n).sqrt()
            z = ab_n.sqrt()*z0 + (1-ab_n-sigma**2).clamp(min=0).sqrt()*eps
            if eta > 0:
                z = z + sigma * torch.randn_like(z)
    """)

    say("""
    Note the clamp on z0. The model's domain here is an asinh stretch, and
    inverting asinh is EXPLOSIVE at the bright end -- for m31bK50 a normalized
    1.0 maps to flux 1780 but 1.2 maps to 2.6e4. An unclamped early (high-t)
    x0 estimate can blow straight through sinh. This clamp is a domain-
    specific guard, not part of textbook DDIM.

    Let us run the chain for real, at several step counts and eta values.
    """)

    ctx = Ctx(args)
    model, T, ab = ctx.model, ctx.T, ctx.ab
    x0, y = ctx.x0, ctx.y

    @torch.no_grad()
    def chain(t0, n_steps, eta, seed=0, start=None):
        g = torch.Generator().manual_seed(seed)
        if start is None:
            z = torch.randn(y.shape, generator=g)             # from pure noise
        else:
            a = ab[t0]
            z = a.sqrt() * start + (1 - a).sqrt() * torch.randn(
                y.shape, generator=g)
        grid = np.unique(np.linspace(0, int(t0), max(n_steps, 1)).astype(int))[::-1]
        z0 = z
        for i, tc in enumerate(grid):
            abt = ab[int(tc)]
            tt = torch.full((1,), int(tc), dtype=torch.long)
            eps = model(z, y, tt)
            # clamp to (0,1), the training range -- this is the real solver's
            # --clamp default. The asinh inverse is explosive at the top end,
            # so an unclamped high-t x0 estimate can blow through sinh and
            # report a flux ratio in the hundreds.
            z0 = ((z - (1 - abt).sqrt() * eps) / abt.sqrt()).clamp(0.0, 1.0)
            if i + 1 >= len(grid):
                break
            abn = ab[int(grid[i + 1])]
            s = eta * ((1 - abn) / (1 - abt)).sqrt() * (1 - abt / abn).sqrt()
            z = abn.sqrt() * z0 + (1 - abn - s ** 2).clamp(min=0).sqrt() * eps
            if eta > 0:
                z = z + s * torch.randn(z.shape, generator=g)
        return z0

    s_tru, _ = ctx.report(x0)
    s_obs = sharpness(ctx.y_flux.numpy()[0, 0], ctx.peaks)
    print(f"  Reference (flux-space, at the {len(ctx.peaks)} brightest truth "
          f"sources):")
    print(f"    observed sharpness = {s_obs:.4f}   "
          f"truth sharpness = {s_tru:.4f}")
    print(f"  Generating from PURE NOISE, conditioned on the blurry patch:")
    print(f"    {'steps':>6} {'eta':>5} {'sharp':>8} {'flux/truth':>11} "
          f"{'rel err':>9} {'time':>7}")
    results = {}
    for steps, eta in [(5, 0.0), (20, 0.0), (50, 0.0), (200, 0.0),
                       (200, 0.5), (200, 1.0)]:
        t1 = time.time()
        z = chain(T - 1, steps, eta)
        dt = time.time() - t1
        results[(steps, eta)] = z
        sh, fr = ctx.report(z)
        print(f"    {steps:6d} {eta:5.1f} {sh:8.4f} {fr:11.3f} "
              f"{float((z-x0).norm()/x0.norm()):9.3f} {dt:6.1f}s")
    print()

    say("""
    Two effects to read off.

    STEP COUNT. 5 steps is not a cheap approximation, it is broken -- the flux
    ratio is far off and the sharpness is meaningless, because each step has
    to leap so far that the x0 estimate is nonsense and the clamp is doing the
    work. By 50 steps the flux ratio is within a percent or two and things
    have essentially converged; 200 adds little. Cost is exactly linear --
    every step is one network call -- so ~50 is the knee for this model.

    ETA, AND AN HONEST CAVEAT. Here the stochastic settings score BETTER: at
    eta=0.5 and 1.0 the sharpness lands almost exactly on the truth's, while
    eta=0 undershoots it. Do not over-generalize that. This is one patch,
    generated from pure noise with no data term, scored on one summary
    statistic.

    Your benchmark's finding -- that eta costs photometric scatter -- was
    measured somewhere else entirely: inside the ADMM, over thousands of
    stars, scoring per-source flux scatter rather than a single patch's mean
    concentration. Both can be true. Stochasticity helps a free-running
    generator find the sharp manifold, and hurts when you need the same
    star measured the same way twice. Which regime you are in decides the
    setting; that is why it is a flag and not a constant.
    """)

    # --- stochasticity demo ----------------------------------------------
    print("  Same conditioning, four different seeds -- how far apart are the")
    print("  answers? (per-pixel std across seeds, in flux, / the mean image)")
    for eta in (0.0, 1.0):
        zs = [chain(T - 1, 50, eta, seed=s) for s in (0, 1, 2, 3)]
        stack = np.stack([ctx.flux(z).numpy()[0, 0] for z in zs])
        spread = float(stack.std(axis=0).mean() / np.abs(stack.mean()))
        print(f"    eta={eta:.1f}: across-seed spread = {spread:.4f}")
    print()

    say("""
    That comparison may not come out the way you expect, and it is worth
    sitting with. eta=0 is deterministic GIVEN the starting noise -- but the
    starting noise still differs per seed, and DDIM's deterministic map
    faithfully carries that initial difference all the way to the output.
    eta=1 injects fresh noise at every step, and that repeated perturbation
    lets the trajectory be pulled back toward the conditional posterior at
    each step instead of coasting along whatever path its initial draw
    selected.

    So "stochastic sampler" does not imply "more variable output". This is the
    same effect your own notes recorded from the other direction: the
    deterministic chain is close to an identity map, and per-step noise is
    what actually moves the iterate. Whether that variability helps or hurts
    depends on what you want -- for one accurate reconstruction, eta=0 plus a
    fixed seed is reproducible, and your benchmark found eta costs
    photometric scatter.
    """)

    fig, axes = plt.subplots(1, 6, figsize=(15, 2.7))
    axes[0].imshow(ctx.y_flux[0, 0], cmap="magma")
    axes[0].set_title(f"observed\nsharp {s_obs:.3f}", fontsize=9)
    axes[1].imshow(ctx.x0_flux[0, 0], cmap="magma")
    axes[1].set_title(f"truth\nsharp {s_tru:.3f}", fontsize=9)
    for j, k in enumerate([(5, 0.0), (20, 0.0), (200, 0.0), (200, 1.0)]):
        z = results[k]
        axes[j + 2].imshow(ctx.flux(z)[0, 0], cmap="magma")
        axes[j + 2].set_title(f"{k[0]} steps, eta={k[1]}\n"
                              f"sharp {ctx.report(z)[0]:.3f}", fontsize=9)
    for a in axes:
        a.axis("off")
    fig.suptitle("Section 5: reverse-chain sampling (shown in flux)", fontsize=11)
    savefig(fig, "s5_sampling.png")


# ===========================================================================
# SECTION 6 -- One step is not a denoiser
# ===========================================================================

def section_6(args):
    head(6, "One step is not a denoiser -- the expensive lesson")

    say("""
    This section is the hinge between "a diffusion model that generates
    images" and "a diffusion model used as a prior inside a solver", and it is
    where this project lost real time. It deserves its own section.

    Plug-and-play methods (RED, PnP-ADMM, Graikos) all want an object D(x):
    hand it a somewhat-wrong image, get back a more-prior-like image. The
    obvious candidate is one Tweedie step -- one network call, done.

    IT DOES NOT WORK, and the reason is not a bug. E[x0 | x_t] at small t is
    NEARLY THE IDENTITY BY CONSTRUCTION. If the noise level is small, the
    posterior over x0 is tight around x_t, so its mean is ~x_t. Worse, your
    identity_frac training term explicitly TEACHES the model to be the
    identity on the sharp manifold, for good reasons (Section 4).

    So one step returns roughly what you gave it. Sharpness in a diffusion
    model is not a property of the network -- it is a property of the ITERATED
    CHAIN. Each step's re-noising moves the iterate to a genuinely different
    point, and the accumulation of many small corrections is what carries a
    blurry input onto the sharp manifold.

    Measure it.
    """)

    ctx = Ctx(args)
    model, T, ab = ctx.model, ctx.T, ctx.ab
    x0, y = ctx.x0, ctx.y
    # The blurry image expressed in the model's IMAGE domain. Feeding the
    # observed-normalized array here instead is the domain error that makes
    # the flux ratios come out ~0.7 and the whole demo lie to you.
    v_in = ctx.y_as_ideal

    @torch.no_grad()
    def tweedie_chain_local(v, t0, n_steps, eta=0.0, renoise=True, seed=0,
                            clamp=(0.0, 1.0)):
        """A faithful miniature of red_pnp_deconvolve.py:222 tweedie_chain."""
        g = torch.Generator().manual_seed(seed)
        a0 = ab[int(t0)]
        x_t = a0.sqrt() * v                       # scale in, do NOT add noise
        if renoise:
            x_t = x_t + (1 - a0).sqrt() * torch.randn(v.shape, generator=g)
        grid = np.unique(np.linspace(0, int(t0), max(n_steps, 1)).astype(int))[::-1]
        z0 = x_t
        for i, tc in enumerate(grid):
            abt = ab[int(tc)]
            tt = torch.full((1,), int(tc), dtype=torch.long)
            eps = model(x_t, y, tt)
            z0 = ((x_t - (1 - abt).sqrt() * eps) / abt.sqrt()).clamp(*clamp)
            if i + 1 >= len(grid):
                break
            abn = ab[int(grid[i + 1])]
            s = eta * ((1 - abn) / (1 - abt)).sqrt() * (1 - abt / abn).sqrt()
            x_t = abn.sqrt() * z0 + (1 - abn - s ** 2).clamp(min=0).sqrt() * eps
            if eta > 0:
                x_t = x_t + s * torch.randn(x_t.shape, generator=g)
        return z0

    s_obs = sharpness(ctx.y_flux.numpy()[0, 0], ctx.peaks)
    s_tru, _ = ctx.report(x0)

    say(f"""
    Feed the BLURRY patch in and ask the chain to sharpen it. The target is
    the truth's sharpness, {s_tru:.4f}; we start at the observed's
    {s_obs:.4f}. (The target is to MATCH, not to maximise -- overshooting
    means you have invented structure.)
    """)

    print(f"    {'t0':>5} {'n_steps':>8} {'sharp':>8} {'flux/truth':>11} "
          f"{'rel err':>9} {'||D(v)-v||/||v||':>17}")
    rows = []
    for t0 in (5, 20, 75, 150):
        for n in (1, 2, 5, 20, 50):
            z = tweedie_chain_local(v_in, t0, n)
            move = float((z - v_in).norm() / v_in.norm())
            sh, fr = ctx.report(z)
            rows.append((t0, n, sh, fr,
                         float((z - x0).norm() / x0.norm()), move))
            print(f"    {t0:5d} {n:8d} {sh:8.4f} {fr:11.3f} "
                  f"{rows[-1][4]:9.3f} {move:17.4f}")
        print()

    say("""
    The n_steps=1 rows are worse than you were probably expecting. At t0=75 a
    single Tweedie step returns something LESS sharp than the blurry image it
    was given, with the flux ratio badly off; at t0=150 it is a disaster. One
    step is not a weak denoiser here, it is a broken one.

    That is E[x0 | x_t] behaving exactly as advertised. Handed a heavily
    noised input, the posterior mean hedges across every image consistent with
    it, and the average of many plausible star fields is a smooth glow -- not
    a star field. The mean of the distribution is not a sample from it, and
    for point sources those two things could hardly be further apart.

    Now read across to n_steps=2 and beyond. The number jumps -- at t0=75,
    from 0.028 to roughly 0.15, most of the way from the blurry 0.059 toward
    the truth's 0.200. Nothing changed except that the model was allowed to
    alternate estimate/re-noise instead of estimating once. Sharpness is a
    property of the ITERATED CHAIN.

    Read the t0 blocks against each other for the other knob. At t0=5 the
    chain saturates immediately and barely leaves the blurry input -- a
    5-timestep window is simply too shallow to travel anywhere, however finely
    you subdivide it. Deeper entry reaches further. So t0 sets how far the
    chain may travel and n_steps sets how finely it walks that distance; they
    are not interchangeable.

    Note also that more steps is not monotonically better -- past a handful,
    sharpness drifts slightly DOWN. Longer chains are more conservative,
    landing nearer the posterior mean. "More compute is better" is not a safe
    assumption here.

    The operational form in this repo: --denoise-steps must be > 1. And the
    accompanying trap your notes record -- switching from one step to a chain
    changes the effective strength of the prior by an order of magnitude, so
    lambda must be RE-TUNED (0.03 -> 0.3 in the RED runs). A chain with a
    stale lambda looks like the chain made things worse.
    """)

    # --- renoise ----------------------------------------------------------
    say("""
    WHY EVERY ROW ABOVE USED --renoise. Look at how the chain starts:

        x_t = sqrt(ab[t0]) * v            # scale only
        x_t += sqrt(1 - ab[t0]) * noise   # only if renoise=True

    Without the second line the input is scaled to the right MAGNITUDE for
    timestep t0 but carries none of the noise that t0 advertises. The timestep
    embedding tells the network "this input is 13% noise"; the input is
    actually nearly clean. That is out-of-distribution in the specific
    direction that makes the model do nothing -- it finds no noise to remove,
    predicts a small eps, and the chain passes the blur straight through.

    Here is that failure, measured:
    """)

    print(f"    {'t0':>5} {'renoise':>9} {'sharp':>8} {'flux/truth':>11} "
          f"{'rel err':>9}")
    for t0 in (20, 75, 150):
        for rn in (False, True):
            z = tweedie_chain_local(v_in, t0, 20, renoise=rn)
            sh, fr = ctx.report(z)
            print(f"    {t0:5d} {str(rn):>9} {sh:8.4f} {fr:11.3f} "
                  f"{float((z-x0).norm()/x0.norm()):9.3f}")
    print()

    say("""
    With renoise=False the chain is inert: the sharpness comes back at
    essentially the blurry input's value no matter how deep you enter or how
    many steps you run. Turn it on and the same chain moves.

    So renoise is not a tuning refinement, it is the condition under which the
    prior engages at all -- which is why your notes call it "the best switch".
    The reason it matters MORE late in a solver run is that the ADMM iterate
    gets cleaner as it converges, so the mismatch between the input's actual
    noise and the noise its timestep implies grows with every iteration.
    Renoising restores the training-time relationship, and sets the amount
    from t0, a quantity with meaning, rather than an unbounded multiplier.
    """)

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for t0 in (5, 20, 75):
        sub = [r for r in rows if r[0] == t0]
        ax.plot([r[1] for r in sub], [r[2] for r in sub], "o-", label=f"t0={t0}")
    ax.axhline(s_tru, ls="--", c="k", label="truth")
    ax.axhline(s_obs, ls=":", c="gray", label="observed (blurry)")
    ax.set_xscale("log"); ax.set_xlabel("chain steps")
    ax.set_ylabel("sharpness (encircled energy, flux)")
    ax.set_title("Section 6: sharpness comes from the CHAIN, not the network")
    ax.legend(fontsize=8)
    savefig(fig, "s6_chain_vs_single_step.png")


# ===========================================================================
# SECTION 7 -- Conditioning and CFG
# ===========================================================================

def section_7(args):
    head(7, "Conditioning and classifier-free guidance")

    say("""
    Your model takes two input channels: x_t and the blurry observation y.
    That makes it a model of p(sharp | blurry), a POSTERIOR. An unconditional
    diffusion model on sharp patches alone would be a model of p(sharp), a
    PRIOR. The distinction is not academic -- it determines whether you are
    allowed to pair the model with a data-fidelity term.

        prior score      grad log p(x)          <- what RED/PnP theory assumes
        posterior score  grad log p(x | y)      <- what a conditional model gives

    The posterior already contains the likelihood. Putting it next to an
    explicit ||y - Ax||^2 term DOUBLE-COUNTS the measurement. cond_denoiser.py
    warns about exactly this in its docstring, and it is why your ADMM script
    has a --drop-conditioning flag: substituting the null token turns the same
    weights back into a legitimate prior so you can isolate the effect.

    Classifier-free guidance is what makes both modes available from one set
    of weights. Train with the conditioning randomly dropped (p_uncond=0.15),
    and at inference blend the two predictions:

        eps = eps_uncond + w * (eps_cond - eps_uncond)

    w = 0 is purely unconditional, w = 1 is purely conditional, w > 1
    EXTRAPOLATES -- exaggerating the difference the conditioning makes, which
    sharpens adherence to y at the cost of diversity and, eventually, of
    fidelity.

    Let us measure how much the conditioning is really doing.
    """)

    ctx = Ctx(args)
    model, T, ab = ctx.model, ctx.T, ctx.ab
    p_unc = ctx.ck.get("p_uncond", 0.0)
    print(f"  Checkpoint p_uncond = {p_unc} "
          f"-> the null token IS trained; unconditional mode is valid.")
    print()

    x0, y = ctx.x0, ctx.y
    null = torch.zeros_like(y)

    # (a) how different are the two eps predictions?
    print("  (a) How much do the conditional and unconditional predictions differ?")
    print(f"      {'t':>5} {'||eps_c - eps_u||/||eps_c||':>28}")
    with torch.no_grad():
        for t in (5, 20, 75, 200, 500, 900):
            tt = torch.full((1,), t, dtype=torch.long)
            a = ab[t]
            xt = a.sqrt() * x0 + (1 - a).sqrt() * torch.randn(
                x0.shape, generator=torch.Generator().manual_seed(0))
            ec = model(xt, y, tt)
            eu = model(xt, null, tt)
            print(f"      {t:5d} {float((ec-eu).norm()/ec.norm()):28.4f}")
    print()

    say("""
    The gap is largest at LOW t. That is the right shape: at high t the input
    is nearly pure noise and there is little the conditioning can usefully
    change, while at low t it is deciding exactly where the point sources go.
    Low t is where the conditioning earns its keep -- the same regime
    --low-t-frac oversamples and the same regime the solvers run in.
    """)

    # (b) guidance sweep through the chain
    @torch.no_grad()
    def chain(guidance, n_steps=30, t0=None, seed=0):
        t0 = T - 1 if t0 is None else t0
        g = torch.Generator().manual_seed(seed)
        z = torch.randn(y.shape, generator=g)
        grid = np.unique(np.linspace(0, int(t0), n_steps).astype(int))[::-1]
        z0 = z
        for i, tc in enumerate(grid):
            abt = ab[int(tc)]
            tt = torch.full((1,), int(tc), dtype=torch.long)
            ec = model(z, y, tt)
            if guidance != 1.0:
                eu = model(z, null, tt)
                eps = eu + guidance * (ec - eu)
            else:
                eps = ec
            z0 = ((z - (1 - abt).sqrt() * eps) / abt.sqrt()).clamp(0.0, 1.0)
            if i + 1 >= len(grid):
                break
            abn = ab[int(grid[i + 1])]
            z = abn.sqrt() * z0 + (1 - abn).sqrt() * eps
        return z0

    s_tru, _ = ctx.report(x0)
    print(f"  (b) A 30-step chain at several guidance weights "
          f"(truth sharpness {s_tru:.4f}):")
    print(f"      {'guidance':>9} {'mode':<22} {'sharp':>8} {'flux/truth':>11} "
          f"{'rel err':>9}")
    outs = {}
    for w, lab in [(0.0, "pure unconditional"), (0.5, "half"),
                   (1.0, "pure conditional"), (2.0, "extrapolated"),
                   (3.0, "extrapolated hard")]:
        z = chain(w)
        outs[w] = z
        sh, fr = ctx.report(z)
        print(f"      {w:9.1f} {lab:<22} {sh:8.4f} {fr:11.3f} "
              f"{float((z-x0).norm()/x0.norm()):9.3f}")
    print()

    say("""
    The w=0 row is the important one. Generating from noise with NO
    conditioning gives a wrong image on every column -- the flux ratio is off
    by a large factor and the rel err is enormous. It is not that the
    unconditional model is untrained; it is that "a plausible star field" and
    "THIS star field" are different requests, and only the second one is
    science. That is the entire content of your finding that every
    unconditional prior in the ADMM came out worse than no prior: generic
    star-field texture is not evidence about where these particular sources
    are.

    Then watch w climb. w=1 (fully conditional) lands in the right
    neighbourhood. w=2 sits close to the truth's sharpness with a flux ratio
    near 1. w=3 pushes sharpness PAST the truth -- and that is the number to
    be suspicious of, not pleased by. Guidance beyond the conditional
    prediction is extrapolation: it exaggerates the difference the
    conditioning makes, which buys contrast that no longer corresponds to
    anything measured. In a source catalogue that surplus contrast is where
    spurious detections come from.
    """)

    fig, axes = plt.subplots(1, 7, figsize=(17, 2.7))
    axes[0].imshow(ctx.y_flux[0, 0], cmap="magma")
    axes[0].set_title("observed", fontsize=9)
    axes[1].imshow(ctx.x0_flux[0, 0], cmap="magma")
    axes[1].set_title(f"truth\nsharp {s_tru:.3f}", fontsize=9)
    for j, w in enumerate([0.0, 0.5, 1.0, 2.0, 3.0]):
        axes[j + 2].imshow(ctx.flux(outs[w])[0, 0], cmap="magma")
        axes[j + 2].set_title(f"w={w}\nsharp {ctx.report(outs[w])[0]:.3f}",
                              fontsize=9)
    for a in axes:
        a.axis("off")
    fig.suptitle("Section 7: classifier-free guidance (shown in flux)", fontsize=11)
    savefig(fig, "s7_guidance.png")


# ===========================================================================
# SECTION 8 -- Plug-and-play ADMM
# ===========================================================================

def section_8(args):
    head(8, "Plug-and-play ADMM: the prior inside a solver")

    say("""
    Section 5 generated images from the model alone. That is a bad way to do
    science: the model can produce anything that LOOKS like a star field, and
    nothing forces the answer to be consistent with your actual measurement.
    Your own numbers say so -- the sampler alone inflates flux by ~49% and
    scatters ~4x worse than the same prior inside a solver.

    So: keep the data. The deconvolution problem is

        minimize  0.5 * ||A x - b||^2  +  lambda * R(x)

    A is convolution by the PSF, b is the observation, R is a regularizer.
    ADMM splits this into two subproblems by introducing a copy z and a dual
    variable u:

        x-update:  x = argmin 0.5||Ax - b||^2 + (rho/2)||x - (z - u)||^2
        z-update:  z = argmin lambda R(z)     + (rho/2)||z - (x + u)||^2
        u-update:  u = u + x - z

    The x-update is a least-squares problem with a ridge, and because A is a
    convolution it is DIAGONAL IN FOURIER SPACE -- an exact closed-form solve,
    one FFT pair, no inner iterations:

        x = F^-1[ (conj(K)*F(b) + rho*F(z-u)) / (|K|^2 + rho) ]

    The z-update is, by definition, the proximal operator of the regularizer.
    THE PLUG-AND-PLAY MOVE is to notice that a proximal operator of a prior is
    just a denoiser -- and then to substitute ANY good denoiser for it, even
    one that is not the prox of any explicit R. That is the whole idea. You
    put your diffusion chain there.

    Which timestep? The z-update is denoising at a noise level set by the
    penalty balance:

        sigma_z = sqrt(lambda / rho)

    and you pick t by matching the schedule's sigma(t) to it -- Section 1's
    sigma(t), reappearing as the thing that couples the solver to the model.
    """)

    code("admm_diffusion_deconvolve.py:973-1043 -- the loop, stripped", """
        for k in range(args.iters):
            # x-update: EXACT Fourier solve
            rhs = Kb + rho * torch.fft.rfft2(z - u)
            x = torch.fft.irfft2(rhs / (K2 + rho), s=(H, W))

            # z-update: the diffusion chain, at the matched timestep
            sigma_z = np.sqrt(args.lam / rho)
            z, t_used = diffusion_denoise(model, x + u, y_z, sigma_z,
                                          args.denoise_steps, alpha_bar, ...)

            # u-update
            u = u + x - z
            rho *= rho_scale                 # the log noise anneal
    """)

    # ------------------------------------------------------------------
    # Build an honest forward operator for the demo.
    # ------------------------------------------------------------------
    say("""
    THE DOMAIN SEAM. Convolution is linear in PHYSICAL FLUX and is not linear
    after an asinh stretch. But the prior was trained in the stretched domain.
    So the solver must hold the data term in flux and cross into normalized
    space only to call the denoiser -- which is exactly the signature of the
    real function:

        diffusion_denoise(model, v_flux, y_z, sigma_z, ..., ideal_norm, ...)

    It takes flux, and it takes the normalization object to cross with. This
    demo does the same thing, so its structure is faithful even though its
    tuning is not.
    """)

    ctx = Ctx(args)
    model, T, ab = ctx.model, ctx.T, ctx.ab
    sig_sched = ((1 - ab) / ab).sqrt()
    inorm = ctx.ideal_norm

    # --- fit the PSF in FLUX, where the blur is actually linear ----------
    ideal, obs = load_patches(args.data, "train", 400)
    IF = ctx.ideal_norm.inverse(torch.from_numpy(ideal))[:, 0]
    OF = ctx.obs_norm.inverse(torch.from_numpy(obs))[:, 0]
    FI, FO = torch.fft.rfft2(IF), torch.fft.rfft2(OF)
    # Least-squares (Wiener) kernel estimate: K = <conj(FI) FO> / <|FI|^2>
    K = (torch.conj(FI) * FO).mean(0) / ((FI.abs() ** 2).mean(0) + 1e-12)
    resid = float((torch.fft.irfft2(FI * K[None], s=(64, 64)) - OF).norm()
                  / OF.norm())
    psf = torch.fft.fftshift(torch.fft.irfft2(K, s=(64, 64)))
    print(f"  Fitted the PSF in FLUX from 400 real (ideal, observed) pairs:")
    print(f"    PSF sums to {float(psf.sum()):.4f}  "
          f"(1.0 = flux-conserving, as a PSF must be)")
    print(f"    PSF peak    {float(psf.max()):.4f}")
    print(f"    forward residual ||K*ideal - observed||/||observed|| "
          f"= {resid:.4f}")
    print()

    say(f"""
    Stop at that residual. It is {resid:.3f}, not zero, and it is measured
    against the REAL observed data using the REAL truth. Some of it is
    measurement noise, some is that one global shift-invariant kernel does not
    perfectly describe the blur.

    Either way it is a FLOOR. It is the data residual the truth itself
    achieves. A solver that drives its residual below this number is not doing
    better than the truth -- it is fitting noise. This is the "match, don't
    minimize" rule from your own m32 work, where you measured the truth's own
    residual at 0.78 and used it as the target rather than as something to
    beat. Here we get to watch it operate on data where we know the answer.
    """)

    K2 = K.abs() ** 2
    x_true = ctx.x0_flux.double()              # truth, in flux
    b = ctx.y_flux.double()                    # the REAL observation, in flux
    y_cond = ctx.y                             # conditioning, observed-normalized
    Kb = torch.conj(K)[None] * torch.fft.rfft2(b[:, 0])

    def data_res(z_flux):
        pred = torch.fft.irfft2(torch.fft.rfft2(z_flux[:, 0]) * K[None],
                                s=(64, 64))[:, None]
        return float((pred - b).norm() / b.norm())

    floor = data_res(x_true)
    s_tru = sharpness(x_true.numpy()[0, 0], ctx.peaks)
    s_b = sharpness(b.numpy()[0, 0], ctx.peaks)

    def rep(z_flux):
        f = z_flux.numpy()[0, 0]
        return (sharpness(f, ctx.peaks),
                float(f.sum() / x_true.numpy()[0, 0].sum()),
                data_res(z_flux))

    @torch.no_grad()
    def prox_chain(v_flux, sigma_z, n_steps, t_max=100, eta=0.0, renoise=True,
                   seed=0, clamp=(0.0, 1.0)):
        """The z-update. Miniature of diffusion_denoise + tweedie_chain:
        cross into the prior's domain, match sigma -> t, run the chain, cross
        back. clamp=(0,1) is the real script's default: the training range."""
        v = inorm.forward(v_flux).float()                    # flux -> normalized
        t0 = int(torch.argmin((sig_sched[:t_max + 1] - sigma_z).abs()).item())
        t0 = max(t0, 1)
        g = torch.Generator().manual_seed(seed)
        a0 = ab[t0]
        x_t = a0.sqrt() * v
        if renoise:
            x_t = x_t + (1 - a0).sqrt() * torch.randn(v.shape, generator=g)
        grid = np.unique(np.linspace(0, t0, max(n_steps, 1)).astype(int))[::-1]
        z0 = x_t
        for i, tc in enumerate(grid):
            abt = ab[int(tc)]
            tt = torch.full((1,), int(tc), dtype=torch.long)
            eps = model(x_t, y_cond, tt)
            z0 = ((x_t - (1 - abt).sqrt() * eps) / abt.sqrt()).clamp(*clamp)
            if i + 1 >= len(grid):
                break
            abn = ab[int(grid[i + 1])]
            s = eta * ((1 - abn) / (1 - abt)).sqrt() * (1 - abt / abn).sqrt()
            x_t = abn.sqrt() * z0 + (1 - abn - s ** 2).clamp(min=0).sqrt() * eps
            if eta > 0:
                x_t = x_t + s * torch.randn(x_t.shape, generator=g)
        return inorm.inverse(z0), t0                         # normalized -> flux

    def admm(iters, rho0, rho_end, lam, steps, use_prior=True, log=True):
        rho = rho0
        scale = (rho_end / rho0) ** (1.0 / max(iters - 1, 1))
        z = b.clone(); u = torch.zeros_like(b)
        hist = []
        for k in range(iters):
            # ---- x-update: exact Fourier solve, in FLUX ----
            rhs = Kb + rho * torch.fft.rfft2((z - u)[:, 0])
            x = torch.fft.irfft2(rhs / (K2[None] + rho), s=(64, 64))[:, None]
            # ---- z-update ----
            if use_prior:
                z, t_used = prox_chain(x + u, float(np.sqrt(lam / rho)),
                                       steps, seed=k)
            else:
                z, t_used = x + u, -1
            # ---- u-update ----
            u = u + x - z
            sh, fr, dr = rep(z)
            hist.append((k, rho, t_used, dr, sh, fr))
            if log and (k % max(iters // 8, 1) == 0 or k == iters - 1):
                print(f"      {k:4d} {rho:9.3f} {t_used:4d} {dr:9.4f} "
                      f"{sh:8.4f} {fr:11.3f}")
            rho *= scale
        return z, hist

    print(f"  Reference (flux space):")
    print(f"    observation b : sharp {s_b:.4f}  flux/truth "
          f"{float(b.sum()/x_true.sum()):.3f}  data res "
          f"{data_res(b):.4f}")
    print(f"    TRUTH         : sharp {s_tru:.4f}  flux/truth 1.000  "
          f"data res {floor:.4f}   <-- the target, not zero")
    print()

    say("""
    Run (a) sets the z-update to the identity -- no prior at all. Work through
    what that does: u stays exactly zero, and the fixed point of the remaining
    recursion satisfies x*|K|^2 = conj(K)*F(b), i.e. x = F(b)/K, the EXACT
    INVERSE FILTER. The rho ridge only slows the approach; it does not change
    the destination. So run (a) is a live demonstration of unregularized
    deconvolution converging to the thing that divides by the PSF's near-zero
    high-frequency modes.
    """)
    print("  (a) NO PRIOR (z-update = identity; converges to the inverse filter):")
    print(f"      {'iter':>4} {'rho':>9} {'t':>4} {'data res':>9} {'sharp':>8} "
          f"{'flux/tru':>11}")
    z_np, h_np = admm(args.admm_iters, 1e-3, 1e-3, 0.0, 0, use_prior=False)
    print()

    print("  (b) DIFFUSION PRIOR, flat rho:")
    print(f"      {'iter':>4} {'rho':>9} {'t':>4} {'data res':>9} {'sharp':>8} "
          f"{'flux/tru':>11}")
    t0 = time.time()
    z_fl, h_fl = admm(args.admm_iters, 1.0, 1.0, 0.05, args.admm_steps)
    print(f"      ({time.time()-t0:.0f}s)")
    print()

    print("  (c) DIFFUSION PRIOR, ANNEALED rho 0.3 -> 30 "
          "(sigma_z shrinks, t walks down):")
    print(f"      {'iter':>4} {'rho':>9} {'t':>4} {'data res':>9} {'sharp':>8} "
          f"{'flux/tru':>11}")
    t0 = time.time()
    z_an, h_an = admm(args.admm_iters, 0.3, 30.0, 0.05, args.admm_steps)
    print(f"      ({time.time()-t0:.0f}s)")
    print()

    print("  SUMMARY -- every column should MATCH the truth's row, not beat it:")
    print(f"    {'method':<28} {'sharp':>8} {'flux/truth':>11} {'data res':>9}")
    sh, fr, dr = rep(b)
    print(f"    {'observation b':<28} {sh:8.4f} {fr:11.3f} {dr:9.4f}")
    for lab, z in [("ADMM, no prior", z_np),
                   ("ADMM + diffusion, flat rho", z_fl),
                   ("ADMM + diffusion, annealed", z_an)]:
        sh, fr, dr = rep(z)
        print(f"    {lab:<28} {sh:8.4f} {fr:11.3f} {dr:9.4f}")
    print(f"    {'TRUTH':<28} {s_tru:8.4f} {1.0:11.3f} {floor:9.4f}")
    print()

    say("""
    THINGS TO READ OFF, and how they map onto knobs you have tuned.

    RUN (a) IS THE WHOLE ARGUMENT FOR HAVING A PRIOR. Look at its data
    residual: it collapses two orders of magnitude BELOW the truth's own. The
    least-squares term, left unchecked, explains the measurement noise as
    signal -- that is what deconvolution being ill-posed means in practice.
    Its sharpness also drifts PAST the truth's. Nothing in the objective knows
    that is wrong; only a prior does.

    And note how easily run (a) could fool you. Its sharpness lands in the
    right neighbourhood and its flux ratio is essentially perfect. If those
    were the only two columns you looked at, you would call it the winner. The
    residual column is what exposes it. This is why the benchmark reports
    several numbers and why the rule is match-don't-minimize on all of them at
    once.

    RUNS (b) AND (c) sit near the truth's residual instead of diving through
    it, and climb toward the truth's sharpness from below. That is the shape
    you want: the data term pins the answer to the measurement, the prior
    stops it chasing noise.

    The 't' column in run (c) walks DOWNWARD. That is the log noise anneal:
    rho grows geometrically, sigma_z = sqrt(lam/rho) shrinks, and the matched
    timestep follows it down. Early iterations denoise aggressively at high t
    (large corrections, coarse structure); late ones polish at low t. This is
    --rho-end, and your notes record it as the thing that removed the
    magnitude-dependent flux bias in SGPnP.

    Notice the 't' column PINS at 100 for the first several iterations in both
    prior runs. That is --t-max clamping the match: sigma_z = sqrt(lam/rho)
    is asking for a deeper timestep than the ceiling allows. The clamp is
    doing real work, which is why t_max behaves as the depth dial in your
    sweeps rather than as an inert safety bound.

    The 'data res' column is the fidelity term, and the TRUTH row of the
    summary is the number to compare against -- not zero. A run that pushes
    its residual below the truth's is fitting noise, and the no-prior run is
    the one to watch for that: with nothing to stop it, least-squares will
    happily explain the noise as signal.

    Same for sharpness and flux: the goal is the truth's value approached from
    either side, not exceeded. Overshooting sharpness means invented
    structure, which in a source catalogue shows up as spurious detections.

    This is also why plain L2 error against the truth is a poor score here and
    why your benchmark does not use it. A smooth, over-regularized image can
    have a better RMSE than a correctly-sharpened one while being useless for
    photometry -- the L2 metric rewards hedging exactly where the science
    needs commitment.

    OTHER KNOBS, now that the machinery is visible:
      --denoise-steps   chain length in the z-update. Must be > 1 (Section 6).
      --renoise         forward-diffuse at chain entry. Usually on.
      --eta             stochasticity per step. Costs photometric scatter.
      --t-max           ceiling on the matched timestep -- the depth dial.
      --avg-last        Polyak-average the last N iterates. ADMM here does not
                        converge in the classical sense (the z-update is not
                        the prox of any convex R, so the fixed-point theory
                        does not apply), and averaging the tail buys a couple
                        of points of completeness essentially for free.
      --drop-conditioning   feed the null token: isolates whether the gain is
                        coming from conditioning or from the prior (Section 7).
    """)

    fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
    for h, lab in [(h_np, "no prior"), (h_fl, "diffusion, flat rho"),
                   (h_an, "diffusion, annealed")]:
        it = [r[0] for r in h]
        ax[0].plot(it, [r[3] for r in h], label=lab)
        ax[1].plot(it, [r[4] for r in h], label=lab)
        ax[2].plot(it, [r[5] for r in h], label=lab)
    ax[0].axhline(floor, ls="--", c="k", lw=0.8)
    ax[0].set_ylabel("data residual (dashed = TRUTH's own)")
    ax[0].set_yscale("log")
    ax[1].axhline(s_tru, ls="--", c="k", lw=0.8)
    ax[1].set_ylabel("sharpness (dashed = truth)")
    ax[2].axhline(1.0, ls="--", c="k", lw=0.8)
    ax[2].set_ylabel("flux / truth (dashed = 1)")
    for a in ax:
        a.set_xlabel("ADMM iteration"); a.legend(fontsize=8)
    fig.suptitle("Section 8: ADMM with and without the diffusion prior "
                 "(dashed = the target, not a bound)", fontsize=11)
    savefig(fig, "s8_admm_convergence.png")

    fig, axes = plt.subplots(1, 5, figsize=(13, 2.8))
    for a, (img, lab) in zip(axes, [
            (b, f"observed\nsharp {s_b:.3f}"),
            (z_np, f"no prior\nsharp {rep(z_np)[0]:.3f}"),
            (z_fl, f"flat rho\nsharp {rep(z_fl)[0]:.3f}"),
            (z_an, f"annealed\nsharp {rep(z_an)[0]:.3f}"),
            (x_true, f"truth\nsharp {s_tru:.3f}")]):
        a.imshow(img.numpy()[0, 0], cmap="magma", vmin=0,
                 vmax=float(x_true.max()) * 0.5)
        a.set_title(lab, fontsize=9); a.axis("off")
    fig.suptitle("Section 8: reconstructions (flux, common stretch)", fontsize=11)
    savefig(fig, "s8_admm_images.png")

    say("""
    WHERE TO GO NEXT IN THE REAL CODE.

    admm_diffusion_deconvolve.py is this loop plus everything this demo threw
    away: the flux/normalized domain seam, gain and sky fitting, per-patch
    sparsity prox, Polyak averaging, chain tracing, float64 paths, and a large
    surface of tuning flags. Now that you can see the skeleton, that file
    should read as a familiar loop with production concerns bolted on.

    Read in this order:
        cond_denoiser.py                 the smallest complete example
        red_pnp_deconvolve.py:222        tweedie_chain, the shared engine
        admm_diffusion_deconvolve.py:973 the loop you just re-implemented
    """)


# ===========================================================================

SECTIONS = [
    (1, "The forward process", section_1),
    (2, "Tweedie and eps-prediction", section_2),
    (3, "The network", section_3),
    (4, "Training", section_4),
    (5, "The reverse process", section_5),
    (6, "One step is not a denoiser", section_6),
    (7, "Conditioning and CFG", section_7),
    (8, "Plug-and-play ADMM", section_8),
]


def main():
    global OUTDIR
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--section", type=int, nargs="+", default=None,
                    help="run only these sections (default: all)")
    ap.add_argument("--list", action="store_true", help="list sections and exit")
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--patch", type=int, default=3,
                    help="which validation patch to use as the running example")
    ap.add_argument("--outdir", type=Path, default=OUTDIR)
    # section 4 knobs (keep the live training run short)
    ap.add_argument("--train-steps", type=int, default=240)
    ap.add_argument("--train-n", type=int, default=512)
    ap.add_argument("--train-bs", type=int, default=16)
    ap.add_argument("--train-channels", type=int, default=32)
    # section 8 knobs
    ap.add_argument("--admm-iters", type=int, default=40)
    ap.add_argument("--admm-steps", type=int, default=6)
    args = ap.parse_args()

    OUTDIR = args.outdir

    if args.list:
        print("Sections:")
        for n, title, _ in SECTIONS:
            print(f"  {n}  {title}")
        return

    if not args.ckpt.exists():
        sys.exit(f"checkpoint not found: {args.ckpt}")
    if not args.data.exists():
        sys.exit(f"dataset not found: {args.data}")

    torch.set_grad_enabled(False)   # sections re-enable where they train

    print(__doc__.split("THE ROAD MAP")[0].strip())
    print()
    print(f"checkpoint : {args.ckpt}")
    print(f"dataset    : {args.data}")
    print(f"figures    : {OUTDIR}/")

    wanted = args.section or [n for n, _, _ in SECTIONS]
    for n, title, fn in SECTIONS:
        if n in wanted:
            if n == 4:
                torch.set_grad_enabled(True)
            fn(args)
            torch.set_grad_enabled(False)

    print()
    print("=" * 78)
    print(f"  Done. Figures in {OUTDIR}/")
    print("=" * 78)


if __name__ == "__main__":
    main()
