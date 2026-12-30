"""
compare_solvers.py

Run the three reconstruction schemes that share the same conditional diffusion
checkpoint on the SAME patches, with the SAME PSF, and score them with the SAME
metrics (solver_metrics.py). Adds two non-diffusion reference points so the
prior's contribution is separable from the data term's.

  observed        the blurred measurement, i.e. do nothing
  wiener          Tikhonov / no-prior solve  x = F^-1[conj(K)B / (|K|^2 + eps)]
                  -- the data term alone, no diffusion model at all
  sampler         pure conditional generation, NO forward operator, NO data
                  term. The model's own opinion. Upper bound on what the
                  prior knows; not constrained to be consistent with y.
  RED             gradient descent on 0.5||Ax-y||^2 + (lam/2)||x - D(x)||^2
                  with D a short reverse chain (--red-denoise-steps)
  ADMM            Deutsch's scheme: exact Fourier x-update, reverse-chain
                  z-update, dual ascent

The point of running all five together is attribution. sampler vs RED/ADMM
separates "the model cannot do this" from "the optimizer cannot do this";
wiener vs RED/ADMM separates "the prior is helping" from "the data term is
doing all the work".

Usage:
  python compare_solvers.py --indices 0:16 --out-dir compare_solvers_out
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
                                gaussian_kernel, make_otf, parse_indices, show,
                                red_denoise)
from admm_diffusion_deconvolve import sigma_of_t, diffusion_denoise
from cond_sample_npy import sample
from train_conditional_diffusion import cosine_alpha_bar
import solver_metrics as SM


# ----------------------------------------------------------------------------
def run_wiener(Kb, K2, eps, H, W):
    """No-prior Tikhonov solve. eps is the ridge; without one this is the
    pure inverse filter and it explodes on the PSF's near-null frequencies."""
    return torch.fft.irfft2(Kb / (K2 + eps), s=(H, W))


@torch.no_grad()
def run_red(model, y_z, y_phys, K, alpha_bar, ideal_norm, args, has_null,
            gen, H, W, lam=None, n_steps=None, iters=None):
    def A(u):
        return torch.fft.irfft2(torch.fft.rfft2(u) * K, s=(H, W))

    def AT(u):
        return torch.fft.irfft2(torch.fft.rfft2(u) * K.conj(), s=(H, W))

    lam = args.red_lam if lam is None else lam
    n_steps = args.red_denoise_steps if n_steps is None else n_steps
    iters = args.red_iters if iters is None else iters
    K2max = float((K.conj() * K).real.max())
    step = 1.0 / (K2max + lam)
    t_sched = np.geomspace(max(args.red_t_start, 1), max(args.red_t_end, 1),
                           iters).astype(int)
    x = y_phys.clone()
    trace = []
    for i in range(iters):
        Dx = red_denoise(model, x, y_z, int(t_sched[i]), alpha_bar, ideal_norm,
                         n_steps=n_steps, has_null=has_null,
                         generator=gen, clamp=(0.0, 1.0))
        x = x - step * (AT(A(x) - y_phys) + lam * (x - Dx))
        x = x.clamp(min=0.0)
        trace.append(float(torch.linalg.vector_norm(A(x) - y_phys)))
    return x, trace


@torch.no_grad()
def run_admm(model, y_z, b, K, K2, Kb, alpha_bar, sigmas, ideal_norm, args,
             has_null, gen, H, W):
    x = b.clone()
    z = b.clone()
    u = torch.zeros_like(b)
    rho = float(args.admm_rho)
    trace = []
    for k in range(args.admm_iters):
        x = torch.fft.irfft2((Kb + rho * torch.fft.rfft2(z - u)) / (K2 + rho),
                             s=(H, W))
        sigma_z = float(np.sqrt(max(args.admm_lam, 1e-12) / max(rho, 1e-12)))
        z, _ = diffusion_denoise(model, x + u, y_z, sigma_z,
                                 args.admm_denoise_steps, alpha_bar, sigmas,
                                 ideal_norm, t_max=args.t_max,
                                 has_null=has_null, generator=gen)
        z = z.clamp(min=0.0)
        u = u + x - z
        trace.append(float(torch.linalg.vector_norm(
            torch.fft.irfft2(torch.fft.rfft2(z) * K, s=(H, W)) - b)))
        rho *= args.admm_rho_scale
    return z, trace


# ----------------------------------------------------------------------------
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
    p.add_argument("--t-max", type=int, default=75)
    p.add_argument("--weights", choices=["ema", "raw"], default="ema")

    p.add_argument("--wiener-eps", type=float, default=1e-2)

    p.add_argument("--sampler-steps", type=int, default=250)
    p.add_argument("--sampler-eta", type=float, default=1.0)

    p.add_argument("--red-lam", type=float, default=0.01)
    p.add_argument("--red-iters", type=int, default=150)
    p.add_argument("--red-denoise-steps", type=int, default=4)
    p.add_argument("--red-t-start", type=int, default=60)
    p.add_argument("--red-t-end", type=int, default=3)
    # the old 1-step configuration, at ITS OWN tuned lambda/iters
    p.add_argument("--red1-lam", type=float, default=0.03)
    p.add_argument("--red1-iters", type=int, default=400)

    p.add_argument("--admm-iters", type=int, default=30)
    p.add_argument("--admm-denoise-steps", type=int, default=8)
    p.add_argument("--admm-rho", type=float, default=3.0)
    p.add_argument("--admm-rho-scale", type=float, default=1.15)
    p.add_argument("--admm-lam", type=float, default=0.01)

    p.add_argument("--skip", default="",
                   help="comma list: wiener,sampler,red1,red,admm")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=Path, default=Path("compare_solvers_out"))
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    gen = torch.Generator(device=device).manual_seed(args.seed)

    model, T, ck = load_checkpoint(args.ckpt, device, weights=args.weights)
    alpha_bar = cosine_alpha_bar(T).to(device)
    sigmas = sigma_of_t(alpha_bar)
    norms = ck["dataset_norm"] or json.loads(
        (args.data_dir / "norm.json").read_text())
    obs_norm, ideal_norm = TorchNorm(norms["observed"]), TorchNorm(norms["ideal"])
    has_null = float(ck.get("p_uncond") or 0.0) > 0.0

    observed = np.load(args.data_dir / f"{args.split}_observed.npy")
    ideal = np.load(args.data_dir / f"{args.split}_ideal.npy")
    idx = parse_indices(args.indices, len(observed))
    y_z = torch.from_numpy(observed[idx]).double().to(device)
    b = obs_norm.inverse(y_z)
    truth = ideal_norm.inverse(
        torch.from_numpy(ideal[idx]).double().to(device))
    B, _, H, W = y_z.shape

    kernel = (gaussian_kernel(args.psf_sigma) if args.psf_sigma is not None
              else load_kernel(args.psf_file))
    K = make_otf(kernel, (H, W), device)
    K2 = (K.conj() * K).real
    Kb = K.conj() * torch.fft.rfft2(b)

    truth_np = truth.cpu().numpy()[:, 0]
    peaks = SM.find_peaks(truth_np)
    ipk = SM.interior_peaks(peaks, H, W)
    print(f"[data] {args.split} {len(idx)} patches, {len(peaks)} sources "
          f"({len(ipk)} interior, used for scoring)")
    print(f"[psf]  {args.psf_file if args.psf_sigma is None else args.psf_sigma}"
          f"  ||A(truth)-b||/||b|| = "
          f"{float(torch.linalg.vector_norm(torch.fft.irfft2(torch.fft.rfft2(truth) * K, s=(H, W)) - b) / torch.linalg.vector_norm(b)):.4f}")

    recons = {"observed": b.cpu().numpy()[:, 0]}

    if "wiener" not in skip:
        print("[run] wiener ...", flush=True)
        recons["wiener (no prior)"] = run_wiener(
            Kb, K2, args.wiener_eps, H, W).cpu().numpy()[:, 0]

    if "sampler" not in skip:
        print(f"[run] sampler ({args.sampler_steps} steps) ...", flush=True)
        z0 = sample(model, y_z, alpha_bar, args.sampler_steps,
                    args.sampler_eta, 1.0, has_null, gen, clamp=(0.0, 1.0))
        recons["sampler (no data term)"] = \
            ideal_norm.inverse(z0).cpu().numpy()[:, 0]

    if "red1" not in skip:
        # The OLD denoiser: one bare Tweedie step. Kept in the comparison as
        # the before-picture -- it is the configuration that produced the
        # ringing, and running it here under identical metrics is the only
        # honest way to show what the chain fix bought.
        print(f"[run] RED, 1-step Tweedie ({args.red1_iters} iters) ...",
              flush=True)
        x1, _ = run_red(model, y_z, b, K, alpha_bar, ideal_norm, args,
                        has_null, gen, H, W, lam=args.red1_lam, n_steps=1,
                        iters=args.red1_iters)
        recons["RED (1-step Tweedie)"] = x1.cpu().numpy()[:, 0]

    if "red" not in skip:
        print(f"[run] RED, {args.red_denoise_steps}-step chain "
              f"({args.red_iters} iters) ...", flush=True)
        x, _ = run_red(model, y_z, b, K, alpha_bar, ideal_norm, args,
                       has_null, gen, H, W)
        recons["RED (chain)"] = x.cpu().numpy()[:, 0]

    if "admm" not in skip:
        print(f"[run] ADMM ({args.admm_iters} iters x "
              f"{args.admm_denoise_steps} steps) ...", flush=True)
        z, _ = run_admm(model, y_z, b, K, K2, Kb, alpha_bar, sigmas,
                        ideal_norm, args, has_null, gen, H, W)
        recons["ADMM"] = z.cpu().numpy()[:, 0]

    # ---- score ----
    bn = float(torch.linalg.vector_norm(b))

    def data_resid(img):
        """||A x - b|| / ||b||: is the reconstruction consistent with what was
        actually measured? The sampler has no data term at all, so this is the
        column where it should lose -- a beautiful patch that does not reblur
        to the observation is a hallucination, not a reconstruction."""
        u = torch.from_numpy(img).double().to(device)[:, None]
        return float(torch.linalg.vector_norm(
            torch.fft.irfft2(torch.fft.rfft2(u) * K, s=(H, W)) - b) / bn)

    rows = []
    for name, img in list(recons.items()) + [("truth", truth_np)]:
        m = SM.evaluate(img, truth_np, peaks)
        m["data_resid"] = data_resid(img)
        rows.append((name, m))
    print("\n" + SM.format_table(rows))

    with open(args.out_dir / "comparison.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["method"] + list(rows[0][1]))
        w.writeheader()
        for n, m in rows:
            w.writerow({"method": n} | m)
    def key(n):
        return "".join(c if c.isalnum() else "_" for c in n).strip("_")

    np.savez_compressed(args.out_dir / "recons.npz",
                        truth=truth_np.astype(np.float32),
                        **{key(n): v.astype(np.float32)
                           for n, v in recons.items()})
    (args.out_dir / "resolved_config.yaml").write_text(
        "\n".join(f"{k}: {v}" for k, v in vars(args).items()) + "\n")

    # ---- figure: one row per patch, one column per method ----
    names = list(recons) + ["ideal (truth)"]
    imgs = list(recons.values()) + [truth_np]
    nshow = min(B, 5)
    fig, ax = plt.subplots(nshow, len(names),
                           figsize=(3.0 * len(names), 3.2 * nshow),
                           squeeze=False)
    for r in range(nshow):
        for c, (n, im) in enumerate(zip(names, imgs)):
            show(ax[r, c], im[r], n if r == 0 else "")
    fig.tight_layout()
    fig.savefig(args.out_dir / "comparison.png", dpi=125)
    plt.close(fig)

    # ---- radial profile at the brightest interior source ----
    if ipk:
        bb, ii, jj = max(ipk, key=lambda q: truth_np[q[0], q[1], q[2]])
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for n, im in zip(names, imgs):
            ax.plot(range(-6, 7), im[bb, ii, jj - 6:jj + 7], marker="o", ms=3,
                    lw=1.2, label=n)
        ax.set_yscale("symlog", linthresh=1.0)
        ax.set_xlabel("pixels from source centre")
        ax.set_ylabel("flux")
        ax.set_title(f"cut through brightest source (patch {idx[bb]})",
                     fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(args.out_dir / "source_profile.png", dpi=130)
        plt.close(fig)

    print(f"\nWrote {args.out_dir}/comparison.png, source_profile.png, "
          f"comparison.csv, recons.npz, resolved_config.yaml")


if __name__ == "__main__":
    main()
