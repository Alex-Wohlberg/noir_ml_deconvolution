"""
l1_deconvolve.py

Classical sparse deconvolution baselines for the m31bK50 patches, scored with
exactly the same pooled-catalogue metric as the diffusion solvers so the
comparison is like-for-like.

Two solvers, both on   min_x  0.5||Ax - b||^2 + tau||x||_1   s.t.  x >= 0 :

  FISTA   accelerated proximal gradient. prox = soft-threshold then clamp.
          Cheap (2 FFTs/iter, no network), so thousands of iterations are
          free -- which matters, because this problem is ill-conditioned and
          L1 completeness keeps climbing for thousands of iterations.

  ADMM-L1 the SAME outer loop as admm_diffusion_deconvolve.py (exact Fourier
          x-update, dual ascent) with the diffusion denoiser swapped for the
          L1 prox. This is the controlled comparison: identical solver,
          identical forward model, only the prior differs.

WHY L1 IS THE RIGHT BASELINE HERE. The ideal patches are essentially a field
of delta functions on a faint background, i.e. genuinely sparse in the PIXEL
basis -- no transform needed. Earlier work in this project found pure L1 at
high iteration count beat every diffusion-prior hybrid it was tried against,
because soft-thresholding ACTIVELY concentrates flux (it zeroes the diffuse
background) whereas a learned denoiser is at best concentration-preserving.

A SCORING CAVEAT YOU MUST READ. completeness_analysis.detect sets its
threshold at med + nsigma * sigma_clipped_std(image). An L1 solution can be
mostly EXACT ZEROS, which drives that std toward zero, which drops the
detection threshold toward zero, which makes almost every nonzero pixel a
"detection". That inflates completeness and spurious together and is an
artefact of the detector meeting a noiseless image, not a real result. This
script therefore reports the background std of every reconstruction next to
its scores; if bg_std is far below the truth's ~0.043, treat that row's
completeness as meaningless.

Usage:
  python l1_deconvolve.py --sweep                  # tau sweep, both solvers
  python l1_deconvolve.py --tau 0.05 --iters 5000  # single run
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
from admm_tune import catalogue_score
from red_pnp_deconvolve import (TorchNorm, load_kernel, gaussian_kernel,
                                make_otf, parse_indices, show, sig_std)


def soft(v, t):
    """Soft-threshold then project onto x >= 0 (the prox of tau||.||_1 + iota_+)."""
    return (v - t).clamp(min=0.0)


def fista(b, K, K2, tau, iters, callback=None):
    H, W = b.shape[-2:]
    A = lambda u: torch.fft.irfft2(torch.fft.rfft2(u) * K, s=(H, W))
    AT = lambda u: torch.fft.irfft2(torch.fft.rfft2(u) * K.conj(), s=(H, W))
    L = float(K2.max())                       # ||A^T A||, = 1 for unit-sum PSF
    step = 1.0 / L
    x = b.clone()
    z = x.clone()
    t = 1.0
    for k in range(iters):
        x_new = soft(z - step * AT(A(z) - b), tau * step)
        t_new = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
        z = x_new + ((t - 1) / t_new) * (x_new - x)
        x, t = x_new, t_new
        if callback and (k % 500 == 0 or k == iters - 1):
            callback(k, x)
    return x


def admm_l1(b, K, K2, Kb, tau, rho, iters):
    """Identical outer loop to the diffusion ADMM; L1 prox in the z-update."""
    H, W = b.shape[-2:]
    x = b.clone(); z = b.clone(); u = torch.zeros_like(b)
    for k in range(iters):
        x = torch.fft.irfft2((Kb + rho * torch.fft.rfft2(z - u)) / (K2 + rho),
                             s=(H, W))
        z = soft(x + u, tau / rho)
        u = u + x - z
    return z


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path,
                   default=Path("/home/alex/noir_ml/global/ml-decon/data/m31bK50"))
    p.add_argument("--split", default="val")
    p.add_argument("--indices", default="0:16")
    p.add_argument("--psf-file", default="psf_50_true.fits")
    p.add_argument("--psf-sigma", type=float, default=None)
    p.add_argument("--tau", type=float, default=0.05)
    p.add_argument("--iters", type=int, default=5000)
    p.add_argument("--rho", type=float, default=1.0, help="ADMM-L1 penalty")
    p.add_argument("--admm-iters", type=int, default=500)
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--taus", default="0.01,0.03,0.1,0.3,1.0",
                   help="comma list of tau values for --sweep")
    p.add_argument("--out-dir", type=Path, default=Path("l1_out"))
    p.add_argument("--write-recon", action="store_true", default=False,
                   help="also write <out-dir>/<config>/{split}_recon.npy in "
                        "admm_diffusion_deconvolve.py's convention -- float64, "
                        "(B,1,H,W) -- so score_recon.py and plot_patches.py "
                        "can put L1 in the same table as the ADMM and DPS "
                        "runs. Note this bypasses the bg_std caveat above: "
                        "score_recon.py thresholds every method at the "
                        "TRUTH's cut, which is what that caveat asks for.")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    norms = json.loads((args.data_dir / "norm.json").read_text())
    onorm, inorm = TorchNorm(norms["observed"]), TorchNorm(norms["ideal"])
    obs = np.load(args.data_dir / f"{args.split}_observed.npy")
    ideal = np.load(args.data_dir / f"{args.split}_ideal.npy")
    idx = parse_indices(args.indices, len(obs))
    b = onorm.inverse(torch.from_numpy(obs[idx]).double())
    truth = inorm.inverse(torch.from_numpy(ideal[idx]).double())
    truth_np = truth.numpy()[:, 0]
    B, _, H, W = b.shape

    kernel = (gaussian_kernel(args.psf_sigma) if args.psf_sigma is not None
              else load_kernel(args.psf_file))
    K = make_otf(kernel, (H, W), torch.device("cpu"))
    K2 = (K.conj() * K).real
    Kb = K.conj() * torch.fft.rfft2(b)
    peaks = SM.find_peaks(truth_np)
    ipk = SM.interior_peaks(peaks, H, W)
    A = lambda u: torch.fft.irfft2(torch.fft.rfft2(u) * K, s=(H, W))
    floor = float((A(truth) - b).norm() / b.norm())

    # per-pixel noise level of the measurement -- sets the sensible tau scale
    noise = float(sig_std((A(truth) - b).numpy()))
    truth_bg = float(sig_std(truth_np))
    print(f"[data] {len(idx)} patches; measurement noise sigma ~ {noise:.4f}; "
          f"truth background sigma ~ {truth_bg:.4f}; data-residual floor {floor:.4f}")

    hdr = (f"{'config':<22}{'compl':>8}{'spur':>7}{'flux':>7}{'sct68':>7}"
           f"{'<10%':>7}{'<20%':>7}{'conc':>7}{'bg_std':>8}{'Nrec':>6}")
    print(); print(hdr); print("-" * len(hdr))

    def report(name, x):
        xn = x.numpy()[:, 0]
        s = catalogue_score(xn, truth_np)
        bg = float(sig_std(xn))
        flag = "  <-- bg_std collapsed, completeness NOT trustworthy" \
            if bg < 0.25 * truth_bg else ""
        print(f"{name:<22}{s['compl']:>7.1f}%{s['spur']:>6.1f}%{s['flux']:>7.3f}"
              f"{s['sct68']:>7.3f}{s['w10']:>6.1f}%{s['w20']:>6.1f}%"
              f"{SM.concentration(xn, ipk):>7.3f}{bg:>8.4f}{s['n_recon']:>6d}{flag}",
              flush=True)
        s.update(config=name, conc=SM.concentration(xn, ipk), bg_std=bg)
        return s, xn

    s, _ = report("truth", truth)
    report("observed", b)

    rows = []
    recons = {}
    if args.sweep:
        taus = [float(t) for t in args.taus.split(",")]
        for tau in taus:
            r, xn = report(f"FISTA tau={tau:g} it{args.iters}",
                           fista(b, K, K2, tau, args.iters))
            rows.append(r); recons[f"fista_tau{tau:g}"] = xn
        for tau in taus:
            r, xn = report(f"ADMM-L1 tau={tau:g} rho{args.rho:g}",
                           admm_l1(b, K, K2, Kb, tau, args.rho, args.admm_iters))
            rows.append(r); recons[f"admml1_tau{tau:g}"] = xn
    else:
        r, xn = report(f"FISTA tau={args.tau} it{args.iters}",
                       fista(b, K, K2, args.tau, args.iters))
        rows.append(r); recons["fista"] = xn
        r, xn = report(f"ADMM-L1 tau={args.tau} rho{args.rho}",
                       admm_l1(b, K, K2, Kb, args.tau, args.rho, args.admm_iters))
        rows.append(r); recons["admm_l1"] = xn

    with open(args.out_dir / "l1_metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sorted({k for r in rows for k in r}))
        w.writeheader(); w.writerows(rows)
    np.savez_compressed(args.out_dir / "l1_recons.npz",
                        truth=truth_np.astype(np.float32),
                        **{k: v.astype(np.float32) for k, v in recons.items()})
    if args.write_recon:
        # float64 and (B,1,H,W): the npz above is float32 for size, but these
        # are what the photometry is measured from, so keep the solver's own
        # precision rather than the archive's.
        for k, v in recons.items():
            d = args.out_dir / k
            d.mkdir(parents=True, exist_ok=True)
            np.save(d / f"{args.split}_recon.npy",
                    np.asarray(v, np.float64)[:, None])
        print(f"[recon] wrote {len(recons)} x {args.out_dir}/<config>/"
              f"{args.split}_recon.npy")
    print(f"\nWrote {args.out_dir}/l1_metrics.csv, l1_recons.npz")


if __name__ == "__main__":
    main()
