"""
final_photometry.py

Produce the deliverable: the best reconstructions, plus a PER-STAR flux
comparison against the truth. Aggregate flux ratios hide the thing that
matters -- a solver can sit at flux_ratio 1.00 while individual stars scatter
±50% in opposite directions -- so this plots every star's recovered flux
against its true flux and reports the bias, the scatter, and the fraction
recovered to within 10% / 20%.

Runs three tuned configurations (see the sweep tables in
compare_solvers_out/tuning_summary.txt for why these three):

  RED-sharp    lam 0.3, 150 iters, t 60->3, 4 chain steps
               the sharpest solver found; concentration 0.770 vs truth 0.749
  RED-phot     lam 0.3, 100 iters, t 60->3, 4 chain steps
               same solver stopped earlier; less sharp but the best per-star
               photometry, because the extra 50 iterations push the data
               residual BELOW the noise floor (0.047 vs 0.059) i.e. into
               overfitting
  ADMM         30 iters, 16 chain steps, rho 3.0 x1.15, lam 0.01, t_min 10
               best ADMM found; lowest source-pixel RMSE

Usage:
  python final_photometry.py --out-dir final_out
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

import solver_metrics as SM
from red_pnp_deconvolve import (TorchNorm, load_checkpoint, load_kernel,
                                gaussian_kernel, make_otf, parse_indices, show,
                                red_denoise)
from admm_diffusion_deconvolve import sigma_of_t, diffusion_denoise
from cond_sample_npy import sample
from train_conditional_diffusion import cosine_alpha_bar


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
    p.add_argument("--aperture", type=int, default=1,
                   help="photometry half-box; 1 = 3x3")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=Path, default=Path("final_out"))
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    model, T, ck = load_checkpoint(args.ckpt, dev)
    ab = cosine_alpha_bar(T).to(dev)
    sigmas = sigma_of_t(ab)
    nrm = ck["dataset_norm"] or json.loads(
        (args.data_dir / "norm.json").read_text())
    onorm, inorm = TorchNorm(nrm["observed"]), TorchNorm(nrm["ideal"])
    has_null = float(ck.get("p_uncond") or 0) > 0

    obs = np.load(args.data_dir / f"{args.split}_observed.npy")
    ideal = np.load(args.data_dir / f"{args.split}_ideal.npy")
    idx = parse_indices(args.indices, len(obs))
    y_z = torch.from_numpy(obs[idx]).double().to(dev)
    b = onorm.inverse(y_z)
    truth = inorm.inverse(torch.from_numpy(ideal[idx]).double().to(dev))
    truth_np = truth.numpy()[:, 0] if dev.type == "cpu" else truth.cpu().numpy()[:, 0]
    B, _, H, W = y_z.shape

    kernel = (gaussian_kernel(args.psf_sigma) if args.psf_sigma is not None
              else load_kernel(args.psf_file))
    K = make_otf(kernel, (H, W), dev)
    K2 = (K.conj() * K).real
    Kb = K.conj() * torch.fft.rfft2(b)
    bn = float(b.norm())

    A = lambda u: torch.fft.irfft2(torch.fft.rfft2(u) * K, s=(H, W))
    AT = lambda u: torch.fft.irfft2(torch.fft.rfft2(u) * K.conj(), s=(H, W))

    @torch.no_grad()
    def run_red(lam, iters, ns, t0, t1):
        g = torch.Generator(device=dev).manual_seed(args.seed)
        step = 1.0 / (float(K2.max()) + lam)
        sch = np.geomspace(max(t0, 1), max(t1, 1), iters).astype(int)
        x = b.clone()
        for i in range(iters):
            Dx = red_denoise(model, x, y_z, int(sch[i]), ab, inorm, n_steps=ns,
                             has_null=has_null, generator=g, clamp=(0., 1.))
            x = (x - step * (AT(A(x) - b) + lam * (x - Dx))).clamp(min=0.)
        return x

    @torch.no_grad()
    def run_admm(iters, ns, rho0, rscale, lam, t_min):
        g = torch.Generator(device=dev).manual_seed(args.seed)
        x = b.clone(); z = b.clone(); u = torch.zeros_like(b); rho = rho0
        for k in range(iters):
            x = torch.fft.irfft2((Kb + rho * torch.fft.rfft2(z - u)) / (K2 + rho),
                                 s=(H, W))
            sig = float(np.sqrt(max(lam, 1e-12) / max(rho, 1e-12)))
            z, _ = diffusion_denoise(model, x + u, y_z, sig, ns, ab, sigmas,
                                     inorm, t_max=75, t_min=t_min,
                                     has_null=has_null, generator=g)
            u = u + x - z
            rho *= rscale
        return z

    peaks = SM.find_peaks(truth_np)
    ipk = SM.interior_peaks(peaks, H, W)
    print(f"[data] {len(idx)} patches, {len(ipk)} interior stars scored")
    print(f"[psf]  noise floor ||A(truth)-b||/||b|| = "
          f"{float((A(truth) - b).norm() / bn):.4f}\n")

    recons = {"observed": b}
    print("[run] sampler ...", flush=True)
    g = torch.Generator(device=dev).manual_seed(args.seed)
    recons["sampler"] = inorm.inverse(
        sample(model, y_z, ab, 250, 1.0, 1.0, has_null, g, clamp=(0., 1.)))
    print("[run] RED-sharp (150 it) ...", flush=True)
    recons["RED-sharp"] = run_red(0.3, 150, 4, 60, 3)
    print("[run] RED-phot (100 it) ...", flush=True)
    recons["RED-phot"] = run_red(0.3, 100, 4, 60, 3)
    print("[run] ADMM (ns16 t_min10) ...", flush=True)
    recons["ADMM"] = run_admm(30, 16, 3.0, 1.15, 0.01, 10)

    npy = {k: (v.cpu().numpy()[:, 0]) for k, v in recons.items()}
    rows = []
    for name, img in list(npy.items()) + [("truth", truth_np)]:
        m = SM.evaluate(img, truth_np, peaks)
        m["data_resid"] = float(
            (A(torch.from_numpy(img).double().to(dev)[:, None]) - b).norm() / bn)
        rows.append((name, m))
    print("\n" + SM.format_table(rows))

    with open(args.out_dir / "final_metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["method"] + list(rows[0][1]))
        w.writeheader()
        for n, m in rows:
            w.writerow({"method": n} | m)
    np.savez_compressed(args.out_dir / "final_recons.npz",
                        truth=truth_np.astype(np.float32),
                        **{k: v.astype(np.float32) for k, v in npy.items()})
    (args.out_dir / "resolved_config.yaml").write_text(
        "\n".join(f"{k}: {v}" for k, v in vars(args).items()) + "\n")

    # ---- per-star flux scatter: recovered vs true ----
    ap = args.aperture
    tflux = np.array([truth_np[bb, i - ap:i + ap + 1, j - ap:j + ap + 1].sum()
                      for bb, i, j in ipk])
    methods = ["sampler", "RED-sharp", "RED-phot", "ADMM"]
    fig, axes = plt.subplots(1, len(methods),
                             figsize=(4.0 * len(methods), 4.2), sharey=True)
    for ax, nm in zip(np.atleast_1d(axes), methods):
        rflux = np.array([npy[nm][bb, i - ap:i + ap + 1, j - ap:j + ap + 1].sum()
                          for bb, i, j in ipk])
        ratio = rflux / tflux
        ax.axhline(1.0, color="k", lw=1)
        ax.fill_between([tflux.min() * 0.7, tflux.max() * 1.4], 0.9, 1.1,
                        color="tab:green", alpha=0.15, label="±10%")
        ax.fill_between([tflux.min() * 0.7, tflux.max() * 1.4], 0.8, 1.2,
                        color="tab:orange", alpha=0.10, label="±20%")
        ax.scatter(tflux, ratio, s=14, alpha=0.7, edgecolor="none")
        ax.set_xscale("log")
        ax.set_xlim(tflux.min() * 0.7, tflux.max() * 1.4)
        ax.set_ylim(0.5, 1.5)
        ax.set_xlabel("true star flux (3x3 sum)")
        m = SM.star_photometry(npy[nm], truth_np, ipk, ap=ap)
        ax.set_title(f"{nm}\nmed {m['phot_median']:.3f}  "
                     f"scat {m['phot_scatter']:.3f}  "
                     f"<10% {m['phot_within10']:.0f}%", fontsize=9)
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("recovered / true")
    np.atleast_1d(axes)[0].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(args.out_dir / "star_flux.png", dpi=130)
    plt.close(fig)

    # ---- patch gallery ----
    names = ["observed"] + methods + ["truth"]
    imgs = [npy["observed"]] + [npy[m] for m in methods] + [truth_np]
    nshow = min(B, 4)
    fig, ax = plt.subplots(nshow, len(names),
                           figsize=(3.0 * len(names), 3.2 * nshow), squeeze=False)
    for r in range(nshow):
        for c, (n, im) in enumerate(zip(names, imgs)):
            show(ax[r, c], im[r], n if r == 0 else "")
    fig.tight_layout()
    fig.savefig(args.out_dir / "final_patches.png", dpi=125)
    plt.close(fig)

    print(f"\nWrote {args.out_dir}/star_flux.png, final_patches.png, "
          f"final_metrics.csv, final_recons.npz")


if __name__ == "__main__":
    main()
