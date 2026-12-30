"""
red_pnp_deconvolve.py

PnP/RED deconvolution driven by the CONDITIONAL diffusion model, running
directly on the generated .npy patch datasets (data/m31bK50 style: the
output of ml-decon's dataset/gen_data.py).

Objective (RED, Romano/Elad/Milanfar 2017; conditional variant):

    min_x  0.5 ||A x - y||^2  +  (lam/2) ||x - D(x; y)||^2

solved by gradient descent with the standard RED gradient

    grad = A^T (A x - y)  +  lam * (x - D(x; y))

where D is a SHORT DETERMINISTIC REVERSE CHAIN of the conditional eps-model,
started at an annealed timestep t:

    z    = ideal_norm.forward(x)                    # flux -> model domain
    x_t  = sqrt(abar_t) * z                         # NO injected noise (RED
                                                    # wants a deterministic
                                                    # denoiser, not a sampler)
    repeat --denoise-steps times, t -> 0:
        eps = eps_theta(x_t, y_norm, t)             # conditioned on observed
        z0  = (x_t - sqrt(1 - abar_t) * eps) / sqrt(abar_t)
        x_t = sqrt(abar_next) * z0 + sqrt(1 - abar_next) * eps   # DDIM, eta=0
    D(x) = ideal_norm.inverse(z0)                   # back to flux

WHY A CHAIN AND NOT ONE TWEEDIE STEP.  The original version of this script ran
exactly one step. That is a correct posterior-mean estimator but a useless RED
denoiser, for a reason that is structural rather than a tuning problem: at
small t, E[x_0 | x_t] is close to the identity by construction, and this
checkpoint's --identity-frac term trains it to be *exactly* the identity on the
sharp manifold. So ||x - D(x)|| collapses, the prior force vanishes, and the
data term runs unopposed -- which is what produced the ringing and the 43%
clamped-to-zero pixels. Measured concentration lift of D on a blurry input:

    1 step,  t=5     0.067 -> 0.244
    1 step,  t>=20   0.067 -> ~0.08
    250-step chain   0.067 -> 0.762      (truth 0.761)

Sharpness in a diffusion model lives in the ITERATED chain. --denoise-steps > 1
is therefore not an optimization, it is what makes the operator a denoiser at
all. The zero-noise entry point is still the configuration --identity-frac
optimizes, so the fixed-point property RED requires is preserved.

Domains
-------
The dataset stores patches in the generator's normalized domain (norm.json,
separate asinh maps for observed and ideal). The model lives there; the
convolution forward model is only linear in PHYSICAL flux. So:
  * conditioning channel  = stored observed patch, used as-is;
  * data term + optimizer = physical flux, via norm.json inverse();
  * D(x) wraps forward/inverse around the model call.
Per RED convention the normalization Jacobian is ignored in the gradient.

Diagnostics
-----------
Every log interval the script prints  cos(x - D(x), x - truth)  averaged over
the batch. This is the go/no-go signal from the earlier RED runs: if the RED
gradient is not positively aligned with the direction toward truth, no lambda
will save the run -- kill it and fix the denoiser instead.

Caveats
-------
  * A is applied by FFT, i.e. periodic boundaries; patch edges see flux from
    outside the patch that the model cannot explain. Metrics crop 4 px.
  * The PSF is the estimated one (psf_true.fits by default); its bandwidth
    bounds what any solver can recover.

Usage (after training a checkpoint):
  python red_pnp_deconvolve.py \
      --ckpt checkpoints_cond_diffusion_npy/best.pt \
      --data-dir /home/alex/noir_ml/global/ml-decon/data/m31bK50 \
      --split val --indices 0:8 \
      --psf-file psf_true.fits \
      --lam 0.1 --iters 300 --t-start 60 --t-end 5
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
from matplotlib.colors import AsinhNorm

# Architecture + schedule come from the trainer so they cannot drift.
from train_conditional_diffusion import (ConditionalFlatCNN, cosine_alpha_bar,
                                         model_from_checkpoint)


# ----------------------------------------------------------------------------
# Normalization (torch port of ml-decon core/normalize.py, from norm.json)
# ----------------------------------------------------------------------------
class TorchNorm:
    """forward: physical flux -> model domain; inverse: back. Exact, unclipped.

    ALWAYS COMPUTES IN float64 AND RETURNS float64, whatever the input dtype.

    This is not defensive style, it is required by the transform's own
    conditioning. `inverse` is median + beta*sinh(y*span + lo_s) with
    span = 13.33 for m31bK50, so d(flux)/dy = beta*span*cosh(...) -- the
    derivative grows exponentially in y. Near the bright end one normalized
    unit is ~14.475 mag, so a float32 rounding of ~6e-8 in y is ~1e-6 mag
    directly, and the sinh amplifies any error accumulated upstream by a
    factor that reaches ~1e6 at y = 1.5. float32 also OVERFLOWS to inf at
    y ~ 2.0, which float64 does not until y ~ 7.
    """

    DTYPE = torch.float64

    def __init__(self, params: dict):
        self.method = params["method"]
        # json floats are already Python (64-bit) floats; keep them that way
        # and only ever build tensors from them at DTYPE.
        self.p = {k: float(v) for k, v in params.items() if k != "method"}
        if self.method not in ("asinh", "linear"):
            raise ValueError(f"unsupported normalization: {self.method}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.p
        x = x.to(self.DTYPE)
        if self.method == "asinh":
            s = torch.asinh((x - p["median"]) / p["beta"])
            return (s - p["lo_s"]) / (p["hi_s"] - p["lo_s"])
        return (x - p["lo"]) / (p["hi"] - p["lo"])

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        p = self.p
        y = y.to(self.DTYPE)
        if self.method == "asinh":
            s = y * (p["hi_s"] - p["lo_s"]) + p["lo_s"]
            return p["median"] + p["beta"] * torch.sinh(s)
        return y * (p["hi"] - p["lo"]) + p["lo"]


# ----------------------------------------------------------------------------
# Forward operator: FFT convolution (periodic), batched (B, 1, H, W)
# ----------------------------------------------------------------------------
def make_otf(kernel: np.ndarray, shape, device):
    k = np.asarray(kernel, dtype=np.float64)
    k = k / k.sum()
    H, W = shape
    pad = np.zeros((H, W))
    kh, kw = k.shape
    pad[:kh, :kw] = k
    # The roll assumes the kernel's peak sits at (kh//2, kw//2). For an
    # EVEN-sized kernel that is off by one whenever the peak is at kh//2 - 1,
    # which silently translates the whole forward model by a pixel. On
    # m32b_psf_v2.fits (64x64, peak at (31,31)) that one pixel took the
    # ef-vs-l160 forward residual from 0.180 to 0.340 and got the file wrongly
    # written off as an unusable operator. Warn rather than silently recentre:
    # a deliberately off-centre kernel is a legitimate thing to hand in, and
    # moving it would change every existing result.
    py, px = np.unravel_index(int(np.argmax(k)), k.shape)
    if (py, px) != (kh // 2, kw // 2):
        import warnings
        warnings.warn(
            f"make_otf: kernel peak is at ({py}, {px}) but the FFT centring "
            f"assumes ({kh // 2}, {kw // 2}); the forward operator will be "
            f"translated by ({py - kh // 2}, {px - kw // 2}) px. Re-centre the "
            f"kernel (an odd-sized crop about its peak is the usual fix).",
            RuntimeWarning, stacklevel=2)
    pad = np.roll(pad, (-(kh // 2), -(kw // 2)), axis=(0, 1))
    # complex128, not complex64: the x-update divides by (|K|^2 + rho) every
    # outer iteration, and psf_50_true's MTF falls to ~2% at the band edge, so
    # the quotient is ill-conditioned exactly where the OTF is smallest.
    K = torch.from_numpy(np.fft.rfft2(pad).astype(np.complex128)).to(device)
    return K


def gaussian_kernel(sigma, truncate=4.0):
    r = max(1, int(truncate * sigma + 0.5))
    ax = np.arange(-r, r + 1)
    xx, yy = np.meshgrid(ax, ax)
    k = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    return (k / k.sum()).astype(np.float64)


def load_kernel(path):
    if path.endswith(".npy"):
        k = np.load(path)
    else:
        from astropy.io import fits
        k = fits.getdata(path)
    return np.asarray(k, dtype=np.float64).squeeze()


# ----------------------------------------------------------------------------
# The denoiser D(x; y) and its checkpoint loader now live in model_denoise.py.
# They are IMPORTED, not duplicated: these names are part of this module's
# public surface (~40 files do `from red_pnp_deconvolve import tweedie_chain`
# or `load_checkpoint`), so re-exporting keeps every caller working while there
# remains exactly one definition of each.
# ----------------------------------------------------------------------------
from model_denoise import (  # noqa: E402,F401  (re-export)
    model_dtype, model_eps, tweedie_chain, red_denoise, load_checkpoint,
)


# ----------------------------------------------------------------------------
# Data loading / indexing
# ----------------------------------------------------------------------------
def parse_indices(spec, n):
    if ":" in spec:
        lo, hi = spec.split(":")
        return list(range(int(lo or 0), min(int(hi or n), n)))
    return [int(s) for s in spec.split(",")]


def sig_std(a, iters=5, k=3.0):
    a = np.asarray(a, np.float64).ravel().copy()
    for _ in range(iters):
        m, s = np.median(a), np.std(a)
        keep = np.abs(a - m) < k * s
        if keep.sum() in (0, a.size):
            break
        a = a[keep]
    return float(np.std(a))


def shared_norm(ref, vmax=None):
    """One AsinhNorm for every panel of a figure, derived from `ref`.

    Pass the TRUTH panel as `ref`. Without this, `show` recomputes the stretch
    per panel from that panel's own min/max/noise, so two panels holding nearly
    identical data can look completely different -- a wing at a few
    ten-thousandths of the peak renders at mid-grey in one panel and black in
    the next. That artifact has repeatedly read as "the reconstruction is
    blurred at bright stars" when the measured radial profiles were identical
    to truth within 3e-4.

    `vmax` defaults to ref.max(); pass an explicit value when a reconstruction
    can legitimately overshoot the truth and you want the excess visible rather
    than saturated.
    """
    return AsinhNorm(linear_width=max(sig_std(ref), 1e-30),
                     vmin=float(ref.min()),
                     vmax=float(ref.max()) if vmax is None else float(vmax))


def row_norm(panels, faint_pct=25.0):
    """One asinh stretch for a whole row, set by the row's BACKGROUND scale.

    This is the stretch to use on m32. Both alternatives are broken here:

    `shared_norm(truth)` sets linear_width = max(sig_std(truth), 1e-30), and
    an m32 ideal patch is a point-source catalogue on an EXACTLY-zero
    background -- sig_std is 0.0, the width collapses to 1e-30, and asinh
    degenerates into a step function at zero. Every panel then renders pure
    black and white and conveys only "is this pixel nonzero".

    A per-panel stretch (show()'s norm=None, or panel_norm) fails the other
    way. Only the truth's width is degenerate, so the truth takes the
    p99.9/100 fallback while every reconstruction takes its own sig_std --
    the truth is drawn with a ~3x larger linear width, up to ~20x on the
    sparse patches. Its background is crushed to black while the recon's
    identical-magnitude background is stretched into visible texture, which
    reads unmistakably as "this solver is fuzzy" for a solver that is not.
    (Measured: sig_std 0.00209 for the ADMM against 0.00258 for the truth --
    the ADMM background is genuinely QUIETER and still renders noisier.)

    So: give every panel in the row ONE width. But do not take it from the
    row's bright end (p99.9/100) -- that was the first attempt and it errs in
    the other direction. On the dense patches it lands 10-38x above the
    background scale, which compresses genuine faint sources to black: idx
    1222 and 1410 have 953 and 540 nonzero truth pixels, and a width of 0.137
    renders essentially all of them as background.

    Take it instead from the background scale the panels actually share --
    the median of the well-defined sigma-clipped stds. That resolves the
    faint regime, which is the regime these figures exist to compare, and is
    identical for every panel so the comparison stays honest. vmax is common
    too, so brightness is comparable across the row.

    Pass the panels that share a scale. Exclude the OBSERVED one: it is
    blurred and sits at a different peak, so it drags the width off the
    reconstruction/truth scale. Give that its own `panel_norm`.

    THE BACKGROUND RULE HAS A DOMAIN, AND THE m32 TRUTH IS OUTSIDE IT. All of
    the above assumes every panel HAS a background. The m32 ideal does not --
    it is a point-source catalogue on an EXACTLY zero floor, so sig_std is
    0.0, not merely small. The rule then takes its width from whichever panel
    does have one, and once --norm none made the reconstructions sparse too
    that width came out 22x BELOW the faintest real source. Measured on
    m32_sim_f555w patch 0: w = 7.03 against a faintest truth source of 166.9,
    vmax 6.67e4. The asinh's linear regime |v| < w then contains nothing but
    the zeros, so zero renders at 0.000, the faintest source at 0.392, and
    NOTHING renders between. That gap is the "truth panel is just on/off"
    artifact. It is a display bug, not the content: those nonzero pixels span
    a ~1000x range.

    So when any panel has NO background at all, the panels do not share one,
    and the width comes instead from the faint-SOURCE scale: for each panel,
    the `faint_pct` percentile of the pixels above its own 3*sig_std noise
    floor, combined across panels by GEOMETRIC mean (widths are multiplicative
    scales; the arithmetic mean would be dragged around by the largest).

    The geometric mean is load-bearing, and the alternative was measured. On
    patch 0 the two faint-source scales are truth 402.6 and recon 43.7. Taking
    the truth's alone fixes the truth (p1/p50/p90 -> 0.070/0.282/0.618) but
    renders the recon at 0.009/0.052/0.382 -- its faint half crushed to black,
    which reads as "the solver found nothing" and is simply the SAME artifact
    pointing the other way. The geometric mean (132.6) gives truth
    0.152/0.393/0.680 and recon 0.024/0.120/0.480: both panels graded, neither
    flattered.

    faint_pct=25 was chosen by sweeping it over 16 patches: it is the largest
    value that keeps every truth's faintest source below 0.22 (no visible gap)
    without pushing the recon's median below 0.079 (still clearly visible).
    faint_pct=35 starts crushing the recon at 0.060.

    Panels that all have a real background -- the ef arms against l160, where
    sig_std is 0.29-0.44 -- never trip this and keep the original rule byte for
    byte. That is why it is a fallback, not a replacement.
    """
    ws = [float(sig_std(p)) for p in panels]
    hi = max(max(float(np.percentile(p, 99.9)) for p in panels), 1e-30)
    good = [w for w in ws if np.isfinite(w) and w > 0]

    def faint(p, s):
        """Low percentile of the pixels that are actually SOURCES in p."""
        src = p[p > max(3.0 * s, 0.0)]
        return float(np.percentile(src, faint_pct)) if src.size else np.nan

    # A panel with sig_std == 0 has no background BY CONSTRUCTION (the m32
    # ideal). Anything merely small still takes the original path -- the test
    # is exact on purpose, so behaviour cannot drift with a noise estimate.
    if len(good) < len(ws):
        fs = [f for f in (faint(p, s) for p, s in zip(panels, ws))
              if np.isfinite(f) and f > 0]
        w = (float(np.exp(np.mean(np.log(fs)))) if fs
             else (float(np.median(good)) if good else hi / 1000.0))
    else:
        w = float(np.median(good)) if good else hi / 1000.0
    return AsinhNorm(linear_width=w, vmin=0.0, vmax=hi)


def show(ax, img, title, norm=None):
    """`norm=None` keeps the old per-panel stretch (every existing caller).

    On m32 point-source data that default is WRONG for the truth panel --
    sig_std is exactly 0 there, so the stretch becomes a black/white step.
    Pass a `row_norm([...])` instead; see its docstring.
    """
    if norm is None:
        norm = AsinhNorm(linear_width=max(sig_std(img), 1e-30),
                         vmin=float(img.min()), vmax=float(img.max()))
    ax.imshow(img, origin="lower", cmap="gray", norm=norm)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default="checkpoints_cond_diffusion_npy/best.pt")
    p.add_argument("--data-dir", type=Path,
                   default=Path("/home/alex/noir_ml/global/ml-decon/data/m31bK50"))
    p.add_argument("--split", choices=["val", "train"], default="val")
    p.add_argument("--indices", default="0:8",
                   help="patches to solve: '0,5,12' or a slice '0:8'")
    p.add_argument("--psf-file", default="psf_true.fits")
    p.add_argument("--psf-sigma", type=float, default=None,
                   help="use a Gaussian PSF of this sigma instead of --psf-file")
    p.add_argument("--lam", type=float, default=0.1,
                   help="RED weight lambda")
    p.add_argument("--iters", type=int, default=300)
    p.add_argument("--t-start", type=int, default=60,
                   help="denoiser timestep at iteration 0 (anneals down). Keep "
                        "<= the checkpoint's low_t_max: that is the regime the "
                        "low-t oversampling actually trained.")
    p.add_argument("--t-end", type=int, default=5)
    p.add_argument("--guidance", type=float, default=1.0,
                   help="classifier-free guidance weight; 1.0 = plain "
                        "conditional (needs p_uncond > 0 in the ckpt otherwise)")
    p.add_argument("--weights", choices=["ema", "raw"], default="ema")
    p.add_argument("--clamp", type=float, nargs=2, default=[0.0, 1.0],
                   metavar=("LO", "HI"),
                   help="clamp D's x0 estimate in NORMALIZED units before the "
                        "asinh inverse. Default [0,1] = the training data's "
                        "exact support; the inverse is explosive past it "
                        "(1.2 -> 14x flux error). Pass a wider range to "
                        "disable the guard.")
    p.add_argument("--denoise-steps", type=int, default=4,
                   help="reverse-chain steps inside D. 1 = the bare Tweedie "
                        "step, which is NOT a usable RED denoiser: at small t "
                        "E[x0|x_t] is nearly the identity, so ||x - D(x)|| is "
                        "tiny and the prior barely acts (measured concentration "
                        "lift on blurry input: 0.067 -> 0.244). >1 makes D an "
                        "actual projection toward the prior manifold. Cost is "
                        "linear in this, so 3-8 is the practical range.")
    p.add_argument("--add-noise", action="store_true",
                   help="inject noise inside D (default OFF -- RED wants a "
                        "deterministic denoiser)")
    p.add_argument("--step-scale", type=float, default=1.0,
                   help=">1 shrinks the gradient step")
    p.add_argument("--no-nonneg", dest="nonneg", action="store_false")
    p.add_argument("--crop", type=int, default=4,
                   help="border crop (px) for metrics, edge/wrap effects")
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=Path, default=Path("red_pnp_out"))
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    gen = torch.Generator(device=device).manual_seed(args.seed)

    # --- model + norms ------------------------------------------------------
    model, T, ck = load_checkpoint(args.ckpt, device, weights=args.weights)
    alpha_bar = cosine_alpha_bar(T).to(device)
    norms = ck["dataset_norm"]
    if norms is None:
        norms = json.loads((args.data_dir / "norm.json").read_text())
        print(f"[norm] checkpoint carried none; using {args.data_dir}/norm.json")
    obs_norm = TorchNorm(norms["observed"])
    ideal_norm = TorchNorm(norms["ideal"])

    # --- data ---------------------------------------------------------------
    observed = np.load(args.data_dir / f"{args.split}_observed.npy")
    ideal = np.load(args.data_dir / f"{args.split}_ideal.npy")
    idx = parse_indices(args.indices, len(observed))
    print(f"[data] {args.split}: solving {len(idx)} patches {idx} "
          f"of {len(observed)}")

    # .double(): the .npy is float32 on disk so the cast is exact, but it keeps
    # every downstream op (norm inverse, FFT, RED recursion) in float64.
    y_z = torch.from_numpy(observed[idx]).double().to(device)     # conditioning
    y_phys = obs_norm.inverse(y_z)                                # data term
    truth = ideal_norm.inverse(
        torch.from_numpy(ideal[idx]).double().to(device))
    B, _, H, W = y_z.shape

    # --- forward operator ---------------------------------------------------
    if args.psf_sigma is not None:
        kernel = gaussian_kernel(args.psf_sigma)
        print(f"[psf] Gaussian sigma={args.psf_sigma}")
    else:
        kernel = load_kernel(args.psf_file)
        print(f"[psf] {args.psf_file}  {kernel.shape}  sum={kernel.sum():.6f}")
    K = make_otf(kernel, (H, W), device)
    K2 = (K.conj() * K).real

    def A(u):
        return torch.fft.irfft2(torch.fft.rfft2(u) * K, s=(H, W))

    def AT(u):
        return torch.fft.irfft2(torch.fft.rfft2(u) * K.conj(), s=(H, W))

    # --- schedule + step size ----------------------------------------------
    t_sched = np.geomspace(max(args.t_start, 1), max(args.t_end, 1),
                           args.iters).astype(int)
    L = float(K2.max())                     # ||A^T A|| (=1 for a unit-sum PSF)
    step = 1.0 / ((L + args.lam) * args.step_scale)
    print(f"[opt] lam={args.lam}  step={step:.4f}  t {args.t_start}->{args.t_end}"
          f"  iters={args.iters}  add_noise={args.add_noise}")

    has_null = float(ck.get("p_uncond") or 0.0) > 0.0
    x = y_phys.clone()                      # init at the observation
    hist = {"data": [], "red": [], "cos": []}
    yn = float(torch.linalg.vector_norm(y_phys))

    for i in range(args.iters):
        t = int(t_sched[i])
        Dx = red_denoise(model, x, y_z, t, alpha_bar, ideal_norm,
                         n_steps=args.denoise_steps,
                         guidance=args.guidance, has_null=has_null,
                         add_noise=args.add_noise, generator=gen,
                         clamp=tuple(args.clamp))
        red = x - Dx
        resid = A(x) - y_phys
        x = x - step * (AT(resid) + args.lam * red)
        if args.nonneg:
            x = x.clamp(min=0.0)

        data_r = float(torch.linalg.vector_norm(resid)) / max(yn, 1e-30)
        red_n = float(torch.linalg.vector_norm(red))
        # go/no-go: is the RED gradient pointed toward the truth?
        u = red.reshape(B, -1)
        v = (x - truth).reshape(B, -1)
        cos = float((torch.sum(u * v, 1)
                     / (u.norm(dim=1) * v.norm(dim=1) + 1e-30)).mean())
        hist["data"].append(data_r)
        hist["red"].append(red_n)
        hist["cos"].append(cos)
        if i % args.log_every == 0 or i == args.iters - 1:
            fr = float(x.sum() / truth.sum())
            print(f"  it {i:4d}  t={t:3d}  ||Ax-y||/||y||={data_r:.4f}  "
                  f"||x-Dx||={red_n:.3e}  cos(red, x-truth)={cos:+.3f}  "
                  f"flux/truth={fr:.3f}", flush=True)
            xn = float(torch.linalg.vector_norm(x))
            # only meaningful when the RED residual is above float32
            # round-trip noise from the asinh forward/inverse pair
            if (i == 3 * args.log_every and np.mean(hist["cos"]) < 0
                    and red_n > 1e-3 * xn):
                print("  [WARN] cos(x-D(x), x-truth) is NEGATIVE on average: "
                      "the RED gradient points AWAY from truth. Past runs with "
                      "this signature never beat the no-prior baseline -- "
                      "consider stopping and re-examining the denoiser.")

    # --- metrics + outputs --------------------------------------------------
    c = args.crop
    crop = np.s_[c:H - c, c:W - c]
    x_np = x.cpu().numpy()
    tr_np = truth.cpu().numpy()
    y_np = y_phys.cpu().numpy()
    Dx_np = Dx.cpu().numpy()

    rows = []
    for b, k in enumerate(idx):
        xf, tf = x_np[b, 0][crop], tr_np[b, 0][crop]
        rows.append({
            "index": k,
            "flux_ratio": float(xf.sum() / max(tf.sum(), 1e-30)),
            "peak_ratio": float(xf.max() / max(tf.max(), 1e-30)),
            "rmse": float(np.sqrt(np.mean((xf - tf) ** 2))),
            "data_resid": hist["data"][-1],
        })
    with open(args.out_dir / "metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n[result] mean flux_ratio={np.mean([r['flux_ratio'] for r in rows]):.4f}"
          f"  mean rmse={np.mean([r['rmse'] for r in rows]):.4e}"
          f"  final cos={hist['cos'][-1]:+.3f}")

    np.save(args.out_dir / f"{args.split}_recon.npy", x_np.astype(np.float32))
    (args.out_dir / "run_config.json").write_text(json.dumps(
        {k: (str(v) if isinstance(v, Path) else v)
         for k, v in vars(args).items()} | {"indices_resolved": idx}, indent=2))

    # per-patch figure (first 6): observed / recon / D(x) / truth
    nshow = min(B, 6)
    fig, ax = plt.subplots(nshow, 4, figsize=(14, 3.6 * nshow), squeeze=False)
    for b in range(nshow):
        show(ax[b, 0], y_np[b, 0], f"observed (idx {idx[b]})")
        show(ax[b, 1], x_np[b, 0],
             f"RED recon  flux/truth={rows[b]['flux_ratio']:.3f}")
        show(ax[b, 2], Dx_np[b, 0], "D(x) final")
        show(ax[b, 3], tr_np[b, 0], "ideal (truth)")
    fig.tight_layout()
    fig.savefig(args.out_dir / "patches.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].semilogy(hist["data"]); ax[0].set_title("||Ax-y|| / ||y||", fontsize=9)
    ax[1].semilogy(hist["red"]);  ax[1].set_title("||x - D(x)||", fontsize=9)
    ax[2].plot(hist["cos"]); ax[2].axhline(0, color="r", lw=0.8)
    ax[2].set_title("cos(x - D(x), x - truth)", fontsize=9)
    for a in ax:
        a.set_xlabel("iteration"); a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.out_dir / "convergence.png", dpi=130)
    plt.close(fig)
    print(f"Wrote {args.out_dir}/patches.png, convergence.png, "
          f"{args.split}_recon.npy, metrics.csv")


if __name__ == "__main__":
    main()
