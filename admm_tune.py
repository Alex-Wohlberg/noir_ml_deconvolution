"""
admm_tune.py

Tune PnP-ADMM for PHOTOMETRY, scored the way it actually matters: pooled
detection + forced aperture photometry over the FULL truth catalogue
(~2000 sources across 16 patches), not the ~75 bright interior stars.

That distinction is the whole point of this script. An earlier tuning round
ranked configurations on 75 bright stars and got the ordering BACKWARDS versus
the full catalogue -- bright sources sit near every method's ceiling, so the
binomial error swamps the differences, and the methods actually differ on the
faint end that the bright cut excludes by construction.

Reported per config:
    compl     % of true sources recovered   (detection)
    spur      % of emitted peaks that match nothing  (the honesty check --
              completeness alone can be bought by emitting more peaks)
    flux      MEDIAN forced-aperture flux ratio at true positions
    sct68     68th percentile of |ratio - 1|          (flux conservation)
    <10/20%   fraction of matched sources within 10 / 20 %
    conc      point-source concentration               (sharpness)

Detection, matching and aperture photometry are imported from
ml-decon's completeness_analysis so the numbers are the same measurement the
rest of the project uses.

Usage:
    python admm_tune.py --stage 1       # coarse: lam, rho, rho_scale
    python admm_tune.py --stage 2       # refine: iters, steps, t_min
    python admm_tune.py --configs custom.json
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/alex/noir_ml/global/ml-decon/evaluation")
import completeness_analysis as CA

import solver_metrics as SM
from red_pnp_deconvolve import (TorchNorm, load_checkpoint, load_kernel,
                                gaussian_kernel, make_otf, parse_indices)
from admm_diffusion_deconvolve import sigma_of_t, diffusion_denoise
from train_conditional_diffusion import cosine_alpha_bar


# ---------------------------------------------------------------------------
# pooled catalogue scoring (in-process; mirrors final_photometry_table.score)
# ---------------------------------------------------------------------------
class Det:
    """Detection/photometry parameters, matching final_photometry_table."""
    nsigma = 5.0
    truth_nsigma = 2.0
    box = 5
    edge = 4
    match_radius = 2.5
    aper = 3.0
    ann_in = 5.0
    ann_out = 8.0


def catalogue_score(recon, truth, d=Det):
    """recon, truth: (B, H, W) physical flux. Pooled over all patches."""
    n_truth = n_recon = n_match = 0
    ratio = []
    for b in range(truth.shape[0]):
        t_xy = CA.detect(truth[b], d.truth_nsigma, d.box, d.edge)
        r_xy = CA.detect(recon[b], d.nsigma, d.box, d.edge)
        n_truth += len(t_xy)
        n_recon += len(r_xy)
        if len(t_xy) == 0:
            continue
        m = CA.match(t_xy, r_xy, d.match_radius)
        n_match += len(m)
        if m:
            idx = np.array(sorted(m))
            fi = CA.aper_flux(truth[b], t_xy[idx], d.aper, d.ann_in, d.ann_out)
            fr = CA.aper_flux(recon[b], t_xy[idx], d.aper, d.ann_in, d.ann_out)
            ok = np.isfinite(fi) & np.isfinite(fr) & (fi > 0)
            ratio.extend((fr[ok] / fi[ok]).tolist())
    r = np.asarray(ratio)
    return dict(
        n_truth=n_truth, n_recon=n_recon,
        compl=100.0 * n_match / max(n_truth, 1),
        spur=100.0 * (n_recon - n_match) / max(n_recon, 1),
        flux=float(np.median(r)) if len(r) else float("nan"),
        sct68=float(np.percentile(np.abs(r - 1), 68)) if len(r) else float("nan"),
        w10=100.0 * np.mean(np.abs(r - 1) < 0.10) if len(r) else float("nan"),
        w20=100.0 * np.mean(np.abs(r - 1) < 0.20) if len(r) else float("nan"),
    )


# ---------------------------------------------------------------------------
STAGE1 = [
    dict(tag="baseline",      lam=0.01,  rho=3.0,  rs=1.15),
    dict(tag="lam0.001",      lam=0.001, rho=3.0,  rs=1.15),
    dict(tag="lam0.003",      lam=0.003, rho=3.0,  rs=1.15),
    dict(tag="lam0.03",       lam=0.03,  rho=3.0,  rs=1.15),
    dict(tag="rho1",          lam=0.01,  rho=1.0,  rs=1.15),
    dict(tag="rho10",         lam=0.01,  rho=10.0, rs=1.15),
    dict(tag="rho30",         lam=0.01,  rho=30.0, rs=1.15),
    dict(tag="flat_rho3",     lam=0.01,  rho=3.0,  rs=1.0),
    dict(tag="rs1.05",        lam=0.01,  rho=3.0,  rs=1.05),
    dict(tag="rs1.30",        lam=0.01,  rho=3.0,  rs=1.30),
]

STAGE2 = [
    dict(tag="it60",   iters=60),
    dict(tag="it15",   iters=15),
    dict(tag="ns4",    steps=4),
    dict(tag="ns16",   steps=16),
    dict(tag="tmin10", t_min=10),
    dict(tag="tmin20", t_min=20),
    dict(tag="tmax40", t_max=40),
    dict(tag="eta0.5", eta=0.5),
]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default="/home/alex/noir_ml/global/ml-decon/"
                                     "checkpoints_cond_diffusion_npy/best.pt")
    p.add_argument("--data-dir", type=Path,
                   default=Path("/home/alex/noir_ml/global/ml-decon/data/m31bK50"))
    p.add_argument("--split", default="val")
    p.add_argument("--indices", default="0:16")
    p.add_argument("--psf-file", default="psf_50_true.fits")
    p.add_argument("--stage", type=int, default=1)
    p.add_argument("--configs", type=Path, default=None,
                   help="JSON list of config dicts, overrides --stage")
    # defaults every config inherits unless it overrides them
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--t-max", type=int, default=75)
    p.add_argument("--t-min", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("admm_tune_out"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
    y_z = torch.from_numpy(obs[idx]).float().to(dev)
    b = onorm.inverse(y_z)
    truth = inorm.inverse(torch.from_numpy(ideal[idx]).float().to(dev))
    truth_np = truth.cpu().numpy()[:, 0]
    B, _, H, W = y_z.shape

    kernel = load_kernel(args.psf_file)
    K = make_otf(kernel, (H, W), dev)
    K2 = (K.conj() * K).real
    Kb = K.conj() * torch.fft.rfft2(b)
    peaks = SM.find_peaks(truth_np)

    @torch.no_grad()
    def run(cfg):
        it = cfg.get("iters", args.iters)
        ns = cfg.get("steps", args.steps)
        rho = float(cfg.get("rho", 3.0))
        rs = float(cfg.get("rs", 1.15))
        lam = float(cfg.get("lam", 0.01))
        t_min = int(cfg.get("t_min", args.t_min))
        t_max = int(cfg.get("t_max", args.t_max))
        eta = float(cfg.get("eta", 0.0))
        eta_end = cfg.get("eta_end", None)
        renoise = bool(cfg.get("renoise", False))
        avg_last = int(cfg.get("avg_last", 0))
        g = torch.Generator(device=dev).manual_seed(args.seed)
        x = b.clone(); z = b.clone(); u = torch.zeros_like(b)
        z_acc, n_acc = None, 0
        ts = []
        for k in range(it):
            x = torch.fft.irfft2((Kb + rho * torch.fft.rfft2(z - u)) / (K2 + rho),
                                 s=(H, W))
            sig = float(np.sqrt(max(lam, 1e-12) / max(rho, 1e-12)))
            eta_k = (eta if eta_end is None
                     else eta + (float(eta_end) - eta) * k / max(it - 1, 1))
            z, t_used = diffusion_denoise(model, x + u, y_z, sig, ns, ab, sigmas,
                                          inorm, t_max=t_max, t_min=t_min,
                                          has_null=has_null, eta=eta_k,
                                          generator=g, renoise=renoise)
            ts.append(t_used)
            if avg_last > 0 and k >= it - avg_last:
                z_acc = z.clone() if z_acc is None else z_acc + z
                n_acc += 1
            u = u + x - z
            rho *= rs
        return (z_acc / n_acc if n_acc else z), ts

    configs = (json.loads(args.configs.read_text()) if args.configs
               else (STAGE1 if args.stage == 1 else STAGE2))

    hdr = (f"{'config':<14}{'compl':>7}{'spur':>7}{'flux':>7}{'sct68':>7}"
           f"{'<10%':>7}{'<20%':>7}{'conc':>7}{'Nrec':>6}  t-walk")
    print(f"\n[catalogue] {len(idx)} patches", flush=True)
    print(hdr); print("-" * len(hdr))
    ref = catalogue_score(truth_np, truth_np)
    print(f"{'truth':<14}{ref['compl']:>6.1f}%{ref['spur']:>6.1f}%"
          f"{ref['flux']:>7.3f}{ref['sct68']:>7.3f}{ref['w10']:>6.1f}%"
          f"{ref['w20']:>6.1f}%{SM.concentration(truth_np, SM.interior_peaks(peaks,H,W)):>7.3f}"
          f"{ref['n_recon']:>6d}", flush=True)

    rows = []
    for cfg in configs:
        t0 = time.time()
        z, ts = run(cfg)
        zn = z.cpu().numpy()[:, 0]
        s = catalogue_score(zn, truth_np)
        s["conc"] = SM.concentration(zn, SM.interior_peaks(peaks, H, W))
        s["tag"] = cfg["tag"]
        s.update({k: v for k, v in cfg.items() if k != "tag"})
        rows.append(s)
        print(f"{cfg['tag']:<14}{s['compl']:>6.1f}%{s['spur']:>6.1f}%"
              f"{s['flux']:>7.3f}{s['sct68']:>7.3f}{s['w10']:>6.1f}%"
              f"{s['w20']:>6.1f}%{s['conc']:>7.3f}{s['n_recon']:>6d}  "
              f"{ts[0]}->{ts[-1]}  ({time.time()-t0:.0f}s)", flush=True)
        np.save(args.out / f"recon_{cfg['tag']}.npy", zn.astype(np.float32))

    out_csv = args.out / f"stage{args.stage}.csv"
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sorted({k for r in rows for k in r}))
        w.writeheader(); w.writerows(rows)
    print(f"\nWrote {out_csv}")
    print("TUNE_STAGE_DONE")


if __name__ == "__main__":
    main()
