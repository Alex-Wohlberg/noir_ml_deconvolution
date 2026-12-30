"""
sdpnp_sweep.py

Does the SGPnP paper's method (Park et al. 2026, arXiv:2604.03603) beat our
multi-step chain at MATCHED COST? And how much of the chain's advantage was
ever real?

Two questions, one sweep, because they share every control.

1. Where should the prior's ascent steps live?
---------------------------------------------
Both schemes take many small steps up the smoothed log-prior. They differ only
in WHERE:

  ours   200 outer iters x a 20-step DDIM chain -- 20 model calls of pure prior
         movement, then ONE data step. The chain is the probability-flow ODE,
         so it returns a SAMPLE from p(x0|x_t), not a mode.
  theirs 4000 outer iters x ONE Tweedie step, with sigma_cond annealed to 0.
         The outer loop IS annealed mean-shift, and the data term participates
         in every single ascent step. Their Thm 2 gives convergence to a
         critical point of the un-smoothed g - log p, i.e. a MAP/mode target.

Same 4000 model calls. Theirs is the better-conditioned arrangement on paper
and comes with guarantees ours forfeits (a chain is not an MMSE denoiser, so
Tweedie does not apply to it and no convergence result survives). Whether that
survives contact with THIS prior is the experiment.

The annealing is matched, not just the cost. BASE's rho 0.1 with rho_scale
1.05 over 200 iters ends at 1646.9, so every arm here is pinned to
--rho 0.1 --rho-end 1646.9 and traverses the SAME sigma_cond = sqrt(lam/rho)
range; only the number of steps along it changes. Without that pin the
comparison is a schedule comparison wearing a cost comparison's clothes.

2. The re-measurement (this is not optional)
--------------------------------------------
`tweedie_chain` built its grid with np.linspace(0, t0, n_steps), and
np.linspace(0, t0, 1) returns [0], not [t0]. So n_steps=1 evaluated the model
at t=0 -- telling it the input was already clean -- and returned ~0.99z -
0.0064eps, a near-identity, for ANY t0. Fixed 2026-08-29.

Every "one Tweedie step does not sharpen" result in this repo went through
that path: the RED (1-step) row in admm_diffusion_deconvolve.py's header
table, the ds1_* arm of admm_sweep_m32.py, and the n_steps=1 rows in
diffusion_crash_course.py. The `ds{1,4,20}_200` arm below re-measures the
1-step-vs-chain question through the FIXED path at equal iterations. Until it
runs, "the chain beats one step" is unsupported -- and note it is also the
premise of question 1, so a surprise here reframes the whole sweep.

What to read
------------
Not `resid`. Pushing the TRUTH through this forward operator leaves 0.7797 on
these patches, so the target is |resid - truth_resid|, not zero -- a config
that drives the residual far below the truth's row is fitting forward-model
error (see noir-ml-m32-forward-model-gain-sky). And do not read completeness
alone: it is scored over matched detections, so a deeper config inflates
photometric scatter by selection. Read completeness against spurious%, and
flux_ratio against 1.0.

Specifically for the mode hypothesis, watch `flux`. MAP under a sparsity-like
prior shrinks amplitudes -- the same bias as the LASSO halo -- so if the
SDPnP arm sharpens while flux_ratio falls, that is the predicted failure and
not a tuning problem.

Run:
    python sdpnp_sweep.py --dry-run      # list configs and total model calls
    python sdpnp_sweep.py --only remeas  # just the re-measurement arm
    python sdpnp_sweep.py
"""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/alex/noir_ml/mycode")
from red_pnp_deconvolve import TorchNorm, load_kernel, make_otf, parse_indices  # noqa: E402
import solver_metrics as sm  # noqa: E402
from compare_cond_uncond_m32 import detection_scores  # noqa: E402

PY = "/opt/conda/miniconda3/envs/py313/bin/python"
CKPT = ("/home/alex/noir_ml/global/ml-decon/"
        "checkpoints_cond_diffusion_npy_m32/best.pt")
DATA = "/home/alex/noir_ml/global/ml-decon/data/m32_klong_nosky"
PSF = "psf_klong_epsf.fits"
IDX = "94,282,470,658,846,1034,1222,1410"
OUT = Path("sweep_sdpnp")

# rho_end is the endpoint BASE's rho_scale=1.05 reaches at 200 iters
# (0.1 * 1.05^199). Pinning it makes every arm traverse one sigma_cond range.
RHO_0, RHO_END = 0.1, 1646.9

BASE = dict(iters=200, denoise_steps=4, rho=RHO_0, rho_end=RHO_END, lam=0.01,
            eta=0.0, t_min=1, t_max=75, renoise=True, inject_scale=1.0)


def configs():
    """(arm, tag, overrides)."""
    c = []

    # -- arm 1: the paper's SDPnP, one Tweedie step per outer iteration ------
    # The NFE curve. 4000 is cost-matched to the control; the shorter ones say
    # whether the outer loop needs the full budget or saturates early.
    #
    # The 200-call point is NOT listed here: it is exactly ds1_200 in the
    # re-measurement arm below, and the cost-matched CONTROL is exactly
    # ds20_200 there. Both arms need those two rows, so they are run once.
    for it in (400, 1000, 2000, 4000):
        c.append(("sdpnp", f"sdpnp_{it}", dict(denoise_steps=1, iters=it)))

    # -- arm 2: what in the paper's recipe actually matters ------------------
    # renoise off = sigma_inject 0 = deterministic SDPnP, which is what their
    # Thm 2 analyses. renoise on is SGPnP; inject_scale 0.01 is the decoupled
    # sigma_cond/sigma_inject = 100 of their CS-MRI ADMM row (+1.88 dB there).
    c.append(("ablate", "sdpnp_4000_noinject",
              dict(denoise_steps=1, iters=4000, renoise=False)))
    c.append(("ablate", "sgpnp_4000_decoupled",
              dict(denoise_steps=1, iters=4000, inject_scale=0.01)))
    # Annealing is the whole mechanism, not a refinement: at large sigma the
    # smoothed prior is UNIMODAL and its mode IS the mean, so mode-seeking only
    # separates from the posterior mean once sigma is small. A flat rho holds
    # sigma_cond fixed and should therefore lose badly. If it does not, the
    # annealing is not doing what Thm 2 says it is.
    c.append(("ablate", "sdpnp_4000_flatrho",
              dict(denoise_steps=1, iters=4000, rho_end=None, rho_scale=1.0)))

    # -- arm 3: the re-measurement, at EQUAL iterations ----------------------
    # Same 200 outer iters, chain length varying. This is the comparison the
    # linspace bug voided; ds1 here is the config that was a near-identity.
    # ds20_200 doubles as the cost-matched CONTROL for arm 1 (4000 calls, the
    # best chain configuration measured to date -- rho 0.1 + a 20-step chain),
    # and ds1_200 doubles as the 200-call point of the SDPnP curve.
    for ds in (1, 4, 20):
        c.append(("remeas", f"ds{ds}_200", dict(denoise_steps=ds, iters=200)))

    # -- arm 4: retune lam/rho FOR the sdpnp arm -----------------------------
    # lam and rho were tuned for the 20-step chain at 200 iterations. The only
    # weakness sdpnp_400 has left is data-term over-fitting (resid 0.685
    # against the truth's own 0.780), and that is exactly what these two knobs
    # move -- so it is probably a retune, not a property of the method.
    #
    # They are coupled and must be swept as such:
    #   rho  is the Tikhonov ridge in the x-update, (conj(K)B + rho F(z-u)) /
    #        (|K|^2 + rho). Large rho = trust the prior/split, small = trust
    #        the data solve. Raising it is the direct fix for over-fitting.
    #   lam  enters ONLY through sigma = sqrt(lam/rho), i.e. it is purely a
    #        timestep knob.
    # So rho alone moves BOTH the balance and the t trajectory. To isolate the
    # balance, scale lam with rho to hold sigma_0 = sqrt(lam/rho) = 0.316.
    # rho_end is scaled with rho too, holding the ratio at 16469, so the anneal
    # SHAPE is fixed and only its offset moves.
    RATIO = RHO_END / RHO_0
    for rho in (0.3, 1.0, 3.0, 10.0):
        c.append(("retune", f"rt_rho{rho:g}",
                  dict(denoise_steps=1, iters=400, rho=rho, lam=0.1 * rho,
                       rho_end=rho * RATIO)))
    # sigma_0 at fixed rho: pure t-trajectory moves. 0.01 is the baseline
    # (sigma_0 = 0.316, which is ABOVE sigma(t_max=75) = 0.131 and so spends
    # its early iterations pinned at the t_max clamp); 0.0017 lands sigma_0 on
    # sigma(75) exactly and removes that clamp.
    for lam in (0.0017, 0.003, 0.03):
        c.append(("retune", f"rt_lam{lam:g}",
                  dict(denoise_steps=1, iters=400, lam=lam)))
    # anneal DEPTH at fixed rho_0: where the schedule stops, not how it starts.
    for end in (164.69, 16469.0):
        c.append(("retune", f"rt_end{end:g}",
                  dict(denoise_steps=1, iters=400, rho_end=end)))

    # -- arm 5: floor the anneal so the prior stays alive -------------------
    # The retune arm above came back INERT (all 9 configs identical to 4dp),
    # and the residual traces say why: sigma_z = sqrt(lam/rho) runs 0.316 ->
    # 0.00246, while sigma(t=1) = 0.00935. The anneal crosses t_min at
    # rho=114.4, which is 72.5% of the way through the ramp -- so the last
    # ~27% of every run is CLAMPED at t=1, where the prior step is nearly the
    # identity and the data step is running alone. rt_end164.69 / rt_end16469
    # still end at sigma 0.008-0.025, i.e. still clamped; none of the 9 kept
    # the prior in play. Every chain arm also records its best primal residual
    # at exactly 72.50% and then degrades 2.4x -- the clamp point.
    #
    # t_min is the knob that floors sigma instead of moving the schedule, so
    # it is not reachable through lam/rho at all. Target is the data-term
    # over-fit: resid 0.685 against the truth's own 0.780.
    #
    # Fraction of the 400 iters spent pinned at the floor, by t_min:
    #   5 -> 41%,  10 -> 49%,  20 -> 59%,  40 -> 70%.
    # t_min=40 holds sigma=0.0755, over 8x the current floor.
    for tm in (5, 10, 20, 40):
        c.append(("tmin", f"tmin{tm}",
                  dict(denoise_steps=1, iters=400, t_min=tm)))
    return c


def run_one(arm, tag, over):
    d = OUT / tag
    if (d / "val_recon.npy").exists():
        return tag, "cached"
    p = dict(BASE, **over)
    cmd = [PY, "-u", "admm_diffusion_deconvolve.py",
           "--prior", "cond", "--ckpt", CKPT, "--data-dir", DATA,
           "--split", "val", "--indices", IDX, "--psf-file", PSF,
           "--split-norms", "--n-show", "0", "--log-every", "500", "--no-fits",
           "--out-dir", str(d),
           "--iters", str(p["iters"]), "--denoise-steps", str(p["denoise_steps"]),
           "--rho", str(p["rho"]), "--lam", str(p["lam"]), "--eta", str(p["eta"]),
           "--t-min", str(p["t_min"]), "--t-max", str(p["t_max"])]
    # --rho-end derives the per-iteration ratio from --iters and overrides
    # --rho-scale, which is exactly what pins the sigma range across arms with
    # different iteration counts. A compounding --rho-scale cannot: 1.05^4000
    # overflows any sane rho.
    if p.get("rho_end") is not None:
        cmd += ["--rho-end", str(p["rho_end"])]
    else:
        cmd += ["--rho-scale", str(p.get("rho_scale", 1.0))]
    if p["renoise"]:
        cmd += ["--renoise", "--inject-scale", str(p["inject_scale"])]
    env = {"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "PATH": "/usr/bin:/bin"}
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if r.returncode:
        return tag, f"FAILED: {r.stderr.strip().splitlines()[-1][:120]}"
    return tag, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", default=None,
                    help="comma-separated arms (control,sdpnp,ablate,remeas) "
                         "or exact tags")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    cfgs = configs()
    if args.only:
        want = set(args.only.split(","))
        cfgs = [c for c in cfgs if c[0] in want or c[1] in want]
    total = sum(dict(BASE, **o)["iters"] * dict(BASE, **o)["denoise_steps"]
                for _, _, o in cfgs)
    print(f"[sweep] {len(cfgs)} configs, {args.jobs} at a time, "
          f"{total:,} model calls total")
    for arm, tag, over in cfgs:
        p = dict(BASE, **over)
        print(f"   {arm:8s} {tag:22s} iters={p['iters']:<5d} "
              f"ds={p['denoise_steps']:<3d} nfe={p['iters']*p['denoise_steps']:<6d} "
              f"renoise={p['renoise']} inject={p['inject_scale']}")
    if args.dry_run:
        return

    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        for tag, status in ex.map(lambda a: run_one(*a), cfgs):
            print(f"[done] {tag:22s} {status}", flush=True)

    # ---------------- score everything through one metric path -------------
    n = json.loads((Path(DATA) / "norm.json").read_text())
    idx = parse_indices(IDX, 10 ** 9)
    o = np.load(Path(DATA) / "val_observed.npy")[idx]
    i = np.load(Path(DATA) / "val_ideal.npy")[idx]
    b = TorchNorm(n["observed"]).inverse(torch.from_numpy(o).double())
    truth = TorchNorm(n["ideal"]).inverse(torch.from_numpy(i).double())
    B, _, H, W = b.shape
    K = make_otf(load_kernel(PSF), (H, W), torch.device("cpu"))
    tnp = truth.numpy()[:, 0]
    peaks = sm.find_peaks(tnp)

    def resid(a):
        t = torch.from_numpy(np.ascontiguousarray(a))[:, None].double()
        Ax = torch.fft.irfft2(K * torch.fft.rfft2(t), s=(H, W))
        return float(torch.linalg.vector_norm(Ax - b)
                     / torch.linalg.vector_norm(b))

    truth_resid = resid(tnp)
    rows = []
    for arm, tag, _ in cfgs:
        f = OUT / tag / "val_recon.npy"
        if not f.exists():
            continue
        img = np.load(f)[:, 0]
        m = sm.evaluate(img, tnp, peaks)
        m.update(detection_scores(np.asarray(img, np.float64), tnp))
        m["resid"] = resid(img)
        m["dresid"] = abs(m["resid"] - truth_resid)
        cfg = json.loads((OUT / tag / "config.json").read_text())
        m["tag"], m["arm"] = tag, arm
        m["nfe"] = cfg["iters"] * cfg["denoise_steps"]
        rows.append(m)

    hdr = (f"{'config':<22}{'resid':>8}{'|Δ|':>7}{'compl%':>8}{'spur%':>7}"
           f"{'sig_mag':>8}{'conc':>7}{'flux':>7}{'phot sct':>9}"
           f"{'int rmse':>9}{'nfe':>7}")
    print(f"\n  truth's own residual = {truth_resid:.4f}  <- the target for "
          f"'resid'; |Δ| is the distance to it")
    print(f"  truth concentration  = {sm.evaluate(tnp, tnp, peaks)['concentration']:.3f}"
          f"   <- match this, do not exceed it\n")
    print(hdr); print("-" * len(hdr))
    last = None
    for r in sorted(rows, key=lambda r: (r["arm"], r["nfe"])):
        if last is not None and r["arm"] != last:
            print()
        last = r["arm"]
        print(f"{r['tag']:<22}{r['resid']:>8.4f}{r['dresid']:>7.4f}"
              f"{r['completeness']:>8.1f}{r['spurious']:>7.1f}"
              f"{r['sig_mag']:>8.3f}{r['concentration']:>7.3f}"
              f"{r['flux_ratio']:>7.3f}{r['phot_scatter']:>9.3f}"
              f"{r['interior_rmse']:>9.4f}{r['nfe']:>7d}")
    print("\n  The three comparisons this table exists to make:")
    print("   1  sdpnp_4000 vs ds20_200 -- SAME 4000 calls, prior steps")
    print("      inside the data loop vs inside a chain. The paper's claim.")
    print("   2  ds1_200 vs ds4_200 vs ds20_200 -- the 1-step-vs-chain question")
    print("      re-measured through the fixed grid, at equal iterations.")
    print("   3  sdpnp_4000_flatrho vs sdpnp_4000 -- if killing the anneal does")
    print("      not hurt, the mode-seeking story is not what is operating.")
    json.dump(rows, open(OUT / "sweep_metrics.json", "w"), indent=2, default=float)


if __name__ == "__main__":
    main()
