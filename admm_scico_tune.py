"""
admm_scico_tune.py

Parameter sweep for admm_scico.py, scored on the metrics that actually matter:
sharpness/concentration, flux relation, and catalogue completeness.

Mirrors admm_tune.py's scoring exactly (same detection, matching and forced
aperture photometry out of ml-decon's completeness_analysis) so SCICO-ADMM
numbers are directly comparable to the hand-rolled FFT-ADMM ones.

The model, data and PSF are loaded ONCE and every config reuses them; a
subprocess-per-config sweep spends more time importing torch than solving.

Usage:
    python admm_scico_tune.py --stage 1        # sigma regime: lam, rho
    python admm_scico_tune.py --stage 2        # chain: steps, iters, t_min
    python admm_scico_tune.py --stage 3        # sparsity / averaging
    python admm_scico_tune.py --configs my.json --indices 0:16
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import scico.numpy as snp
from scico import linop

sys.path.insert(0, "/home/alex/noir_ml/global/ml-decon/evaluation")
import completeness_analysis as CA

import solver_metrics as SM
from admm_scico import (CondDenoise, build_solver, debias, norm_scale_for, run,
                        sigma_of_t, t_for_sigma)
from red_pnp_deconvolve import (TorchNorm, load_checkpoint, load_kernel,
                                parse_indices)
from train_conditional_diffusion import cosine_alpha_bar


class Det:
    """Detection/photometry parameters, identical to admm_tune.Det."""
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


# --------------------------------------------------------------------------
# Stage 1 sets the SIGMA REGIME. lam and rho are not independent -- the prior
# only sees sqrt(lam/rho), so the grid varies that ratio and then rho alone
# (which does change the x-step/split balance at fixed sigma).
STAGE1 = [
    dict(tag="t1_pinned",  lam=1e-8, rho=1.0),     # control: prior off
    dict(tag="lam1e-6",    lam=1e-6, rho=1.0),
    dict(tag="lam1e-5",    lam=1e-5, rho=1.0),
    dict(tag="lam3e-5",    lam=3e-5, rho=1.0),
    dict(tag="lam1e-4",    lam=1e-4, rho=1.0),
    dict(tag="lam3e-4",    lam=3e-4, rho=1.0),
    dict(tag="lam1e-3",    lam=1e-3, rho=1.0),
    dict(tag="lam3e-3",    lam=3e-3, rho=1.0),
    dict(tag="rho0.1",     lam=1e-5, rho=0.1),
    dict(tag="rho0.3",     lam=3e-5, rho=0.3),
    dict(tag="rho3",       lam=3e-4, rho=3.0),
    dict(tag="rho10",      lam=1e-3, rho=10.0),
]

STAGE2 = [
    dict(tag="base"),
    dict(tag="steps2",   steps=2),
    dict(tag="steps4",   steps=4),
    dict(tag="steps16",  steps=16),
    dict(tag="steps24",  steps=24),
    dict(tag="it15",     iters=15),
    dict(tag="it60",     iters=60),
    dict(tag="it100",    iters=100),
    dict(tag="renoise",  renoise=True),
    dict(tag="rs1.05",   rho_scale=1.05),
    dict(tag="rs0.97",   rho_scale=0.97),
    dict(tag="tmin10",   t_min=10),
    dict(tag="tmax40",   t_max=40),
]

STAGE3 = [
    dict(tag="best"),
    dict(tag="avg10",     avg_last=10),
    dict(tag="l1_0.5",    l1=0.5),
    dict(tag="l1_1.0",    l1=1.0),
    dict(tag="l1_2.0",    l1=2.0),
    dict(tag="l1_1_grad", l1=1.0, l1_domain="grad"),
    dict(tag="eta0.3",    eta=0.3),
    dict(tag="clamp1.2",  clamp_hi=1.2),
    dict(tag="noneg_off", nonneg=False),
]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default="/home/alex/noir_ml/global/ml-decon/"
                                     "checkpoints_cond_diffusion_npy/best.pt")
    p.add_argument("--data-dir", type=Path,
                   default=Path("/home/alex/noir_ml/global/ml-decon/data/m31bK50"))
    p.add_argument("--split", default="val")
    p.add_argument("--indices", default="0:8")
    p.add_argument("--psf-file", default="psf_50_true.fits")
    p.add_argument("--stage", type=int, default=1)
    p.add_argument("--configs", type=Path, default=None)
    p.add_argument("--conv-mode", choices=["same", "circular"], default="same")
    p.add_argument("--norm-scale-mode", choices=["local", "secant", "unit"],
                   default="local")
    # defaults every config inherits unless it overrides them
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--lam", type=float, default=1e-4)
    p.add_argument("--rho", type=float, default=1.0)
    p.add_argument("--t-max", type=int, default=75)
    p.add_argument("--t-min", type=int, default=1)
    p.add_argument("--cg-tol", type=float, default=1e-3)
    p.add_argument("--cg-maxiter", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-recon", action="store_true")
    p.add_argument("--rank-by", default="compl",
                   help="metric to sort the final summary by. 'resid' / 'rmse' "
                        "rank on the truth-free data residual (ascending); "
                        "'resid_gap' ranks on |resid - truth's resid|, which is "
                        "the MATCHED criterion, not the minimised one.")
    p.add_argument("--out", type=Path, default=Path("admm_scico_tune_out"))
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
    b_all = onorm.inverse(y_z)
    truth_np = inorm.inverse(
        torch.from_numpy(ideal[idx]).float().to(dev)).cpu().numpy()[:, 0]
    b_np = b_all.cpu().numpy()[:, 0]
    B, _, H, W = y_z.shape

    norm_scale, z_ref, nonlin = norm_scale_for(
        inorm, b_all, args.norm_scale_mode, dev)

    # float64, NOT float32: admm_scico enables jax_enable_x64 and CondDenoise.prox
    # returns float64, which a float32 linop rejects outright.
    psf = np.asarray(load_kernel(args.psf_file), np.float64)
    psf = psf / psf.sum()
    psf_j = snp.array(psf)
    A = (linop.CircularConvolve(h=psf_j, input_shape=(H, W))
         if args.conv_mode == "circular"
         else linop.Convolve(h=psf_j, input_shape=(H, W), mode="same"))

    peaks = SM.find_peaks(truth_np)
    ipk = SM.interior_peaks(peaks, H, W)

    b_l2 = float(np.linalg.norm(b_np))
    truth_l1 = float(np.abs(truth_np).sum())

    def data_terms(img):
        """||Ax - b||/||b||, RMSE of the same residual, and ||x||_1.

        Uses the SAME operator instance the solver minimised through, so the
        number is the solver's own objective and not a re-derived one.
        """
        Ax = np.stack([np.asarray(A(snp.array(np.ascontiguousarray(img[k]))))
                       for k in range(img.shape[0])])
        r = Ax - b_np
        return dict(resid=float(np.linalg.norm(r) / max(b_l2, 1e-30)),
                    rmse=float(np.sqrt((r ** 2).mean())),
                    l1n=float(np.abs(img).sum() / max(truth_l1, 1e-30)))

    def solve(cfg):
        it = int(cfg.get("iters", args.iters))
        ns = int(cfg.get("steps", args.steps))
        lam = float(cfg.get("lam", args.lam))
        rho = float(cfg.get("rho", args.rho))
        rho_scale = float(cfg.get("rho_scale", 1.0))
        t_min = int(cfg.get("t_min", args.t_min))
        t_max = int(cfg.get("t_max", args.t_max))
        eta = float(cfg.get("eta", 0.0))
        eta_end = cfg.get("eta_end", None)
        renoise = bool(cfg.get("renoise", False))
        avg_last = int(cfg.get("avg_last", 0))
        nonneg = bool(cfg.get("nonneg", True))
        l1 = float(cfg.get("l1", 0.0))
        l1_domain = cfg.get("l1_domain", "flux")
        l1_ramp = float(cfg.get("l1_ramp", 0.7))
        clamp = (float(cfg.get("clamp_lo", 0.0)),
                 float(cfg.get("clamp_hi", 1.0)))

        gen = torch.Generator(device=dev).manual_seed(args.seed)
        out, ts = [], []
        for k in range(B):
            b = snp.array(b_np[k])
            prior = CondDenoise(
                model, ab, inorm, y_cond=y_z[k:k + 1], generator=gen,
                lam=lam, n_steps=ns, guidance=float(cfg.get("guidance", 1.0)),
                t_min=t_min, t_max=t_max,
                has_null=has_null, eta=eta, renoise=renoise, clamp=clamp,
                norm_scale=norm_scale, device=dev)
            mad = 1.4826 * float(np.median(np.abs(b_np[k] - np.median(b_np[k]))))
            solver, sparsity = build_solver(
                b, A, prior, rho, it, nonneg, args.cg_tol, args.cg_maxiter,
                l1_weight=l1 * mad, l1_domain=l1_domain, display=False)
            x, _ = run(solver, prior, it, rho_scale=rho_scale,
                       lam_scale=float(cfg.get("lam_scale", 1.0)),
                       eta_end=eta_end, avg_last=avg_last, log_every=0,
                       sparsity=sparsity, l1_final=l1 * mad, l1_ramp=l1_ramp,
                       output=cfg.get("output", "x"))
            if int(cfg.get("debias", 0)) > 0:
                x = debias(x, b, A, iters=int(cfg["debias"]),
                           thresh=float(cfg.get("debias_thresh", 0.0)),
                           thresh_mad=float(cfg.get("debias_mad", 0.0)),
                           nonneg=nonneg)
            out.append(np.asarray(x))
            ts.append(prior.last_t)
        return np.stack(out), ts

    configs = (json.loads(args.configs.read_text()) if args.configs
               else {1: STAGE1, 2: STAGE2, 3: STAGE3}[args.stage])

    hdr = (f"{'config':<12}{'rmse':>9}{'resid':>7}{'|x|1':>7}"
           f"{'compl':>7}{'spur':>7}{'flux':>7}{'sct68':>7}"
           f"{'<10%':>6}{'<20%':>6}{'conc':>7}{'fluxR':>7}{'floor%':>7}"
           f"{'Nrec':>6}  t0   time")
    print(f"\n[data] {B} patches  norm_scale={norm_scale:.4g} "
          f"(mode={args.norm_scale_mode}, z_bg={z_ref:.3f})")
    print(f"[defaults] iters={args.iters} steps={args.steps} lam={args.lam} "
          f"rho={args.rho} conv={args.conv_mode}\n")
    print(hdr)
    print("-" * len(hdr))

    def line(tag, m, extra=""):
        print(f"{tag:<12}{m['rmse']:>9.4f}{m['resid']:>7.3f}{m['l1n']:>7.3f}"
              f"{m['compl']:>6.1f}%{m['spur']:>6.1f}%{m['flux']:>7.3f}"
              f"{m['sct68']:>7.3f}{m['w10']:>5.1f}%{m['w20']:>5.1f}%"
              f"{m['conc']:>7.3f}{m['fluxR']:>7.3f}{m['floor']:>7.2f}"
              f"{m['n_recon']:>6d}  {extra}", flush=True)

    def score(img):
        s = catalogue_score(img, truth_np)
        sm = SM.evaluate(img, truth_np, peaks)
        s["conc"] = sm["concentration"]
        s["fluxR"] = sm["flux_ratio"]
        s["floor"] = sm["floor_frac"]
        s["int_rmse"] = sm["interior_rmse"]
        s.update(data_terms(img))
        return s

    ref = {}
    for tag, img in (("truth", truth_np), ("blurred", b_np)):
        ref[tag] = score(img)
        line(tag, ref[tag])
    print("-" * len(hdr))
    resid_target = ref["truth"]["resid"]

    rows = []
    for cfg in configs:
        t0 = time.time()
        try:
            rec, ts = solve(cfg)
        except Exception as exc:
            print(f"{cfg['tag']:<12}FAILED: {type(exc).__name__}: {exc}",
                  flush=True)
            continue
        s = score(rec)
        s["tag"] = cfg["tag"]
        s["resid_gap"] = abs(s["resid"] - resid_target)
        s.update({k: v for k, v in cfg.items() if k != "tag"})
        rows.append(s)
        line(cfg["tag"], s, f"{ts[0]:3d}  {time.time()-t0:.0f}s")
        if args.save_recon:
            np.save(args.out / f"recon_{cfg['tag']}.npy", rec.astype(np.float32))

    if rows:
        key = args.rank_by
        asc = key not in ("compl", "conc", "w10", "w20")
        ranked = sorted(rows, key=lambda r: (r.get(key, float("inf")) *
                                             (1 if asc else -1)))
        print(f"\n=== ranked by {key} ({'ascending' if asc else 'descending'}) ===")
        print(hdr)
        print("-" * len(hdr))
        for r in ranked:
            line(r["tag"], r)
        print(f"\nBEST[{key}] = {ranked[0]['tag']}  "
              f"rmse={ranked[0]['rmse']:.4f}  resid={ranked[0]['resid']:.3f}")
        print(f"NOTE: the TRUTH's own resid is {resid_target:.3f}. A config far "
              f"BELOW it is fitting model error, not the sky.")

    out_csv = args.out / f"stage{args.stage}.csv"
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sorted({k for r in rows for k in r}))
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {out_csv}")
    print("TUNE_STAGE_DONE")


if __name__ == "__main__":
    main()
