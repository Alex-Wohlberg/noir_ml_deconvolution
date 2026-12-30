"""Build the CEILING dataset: the truth through the exact forward model, noiseless.

    python make_ceiling_data.py [--out data_ceiling]

This is a deliberate inverse crime, and that is the point. The synthetic
observation is

    b = gain * (psf * truth) + sky_k          (no noise at all)

using the SAME psf file and the SAME gain the solver is then run with, so the
forward operator the solver inverts is exactly the one that generated the data.
Every excuse is removed: no noise, no PSF error, no model mismatch, no domain
transfer. Whatever concentration the solver cannot reach HERE, it cannot reach
anywhere, and the deficit is the solver-plus-prior, not the data.

Read the result against these two anchors, not against 1.0:
  truth concentration   0.873  -- the target
  real-data result      0.485  -- what the same solver gets on real patches

  If ceiling ~ 0.87: the machinery can invert its own operator, and the real-data
      gap is noise and PSF bandwidth. Prior work has headroom.
  If ceiling ~ 0.5:  the solver cannot invert its own operator even with perfect
      data. The limit is the deconvolution, not the training. Stop improving the
      prior and re-target the science claim.

THE SKY IS KEPT. It would be cleaner to set sky=0, but the conditional prior was
trained on observed patches WITH their sky and the solver deliberately feeds it
sky-carrying y_z; zeroing it would move the conditioning out of the training
domain and confound a bandwidth question with a domain question.

NOISELESS IS ITSELF SLIGHTLY OUT OF DOMAIN -- the network never saw a noiseless
conditioning image. That cuts the RIGHT way for this test: it can only make the
ceiling look worse than it is, so a high ceiling is trustworthy and a low one
carries this caveat.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from astropy.stats import sigma_clipped_stats

from red_pnp_deconvolve import TorchNorm, load_kernel, make_otf

SRC = Path("/home/alex/noir_ml/global/ml-decon/data/m32_sim_f555w")
IDX = [0, 31, 62, 93, 124, 155, 186, 217,
       248, 279, 310, 341, 372, 403, 434, 465]
PSF = "psf_m32sim_f555w.fits"
GAIN = 0.809


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data_ceiling"))
    ap.add_argument("--gain", type=float, default=GAIN)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    n = json.loads((SRC / "norm.json").read_text())
    obs_n, ide_n = TorchNorm(n["observed"]), TorchNorm(n["ideal"])

    ideal_z = np.load(SRC / "val_ideal.npy")[IDX]            # (B,1,H,W) normalized
    truth = ide_n.inverse(torch.from_numpy(ideal_z).double()).numpy()
    real_obs = obs_n.inverse(
        torch.from_numpy(np.load(SRC / "val_observed.npy")[IDX]).double()).numpy()

    B, _, H, W = truth.shape
    K = make_otf(load_kernel(PSF), (H, W), torch.device("cpu"))
    blur = torch.fft.irfft2(
        torch.fft.rfft2(torch.from_numpy(truth).double()) * K, s=(H, W)).numpy()

    # the real frame's own per-patch sky, so the conditioning stays in-domain
    sky = np.array([sigma_clipped_stats(real_obs[i, 0], sigma=3.0, maxiters=5)[1]
                    for i in range(B)])
    synth = args.gain * blur + sky[:, None, None, None]

    z = obs_n.forward(torch.from_numpy(synth).double()).numpy().astype(np.float32)
    print(f"[ceiling] synthetic observed: flux "
          f"[{synth.min():.4g}, {synth.max():.4g}]  normalized "
          f"[{z.min():.4f}, {z.max():.4f}]")
    print(f"[ceiling] real observed for comparison: normalized "
          f"[{np.load(SRC/'val_observed.npy')[IDX].min():.4f}, "
          f"{np.load(SRC/'val_observed.npy')[IDX].max():.4f}]")
    if z.min() < -0.05 or z.max() > 1.05:
        print("[ceiling] WARNING: normalized range is outside the training "
              "range -- the prior will be extrapolating and the ceiling is a "
              "lower bound only")

    np.save(args.out / "val_observed.npy", z)
    np.save(args.out / "val_ideal.npy", ideal_z.astype(np.float32))
    shutil.copy(SRC / "norm.json", args.out / "norm.json")
    print(f"[ceiling] wrote {B} patches to {args.out}/ (same norm.json)")
    print(f"[ceiling] noise check: ||synth - real_obs||/||real_obs|| = "
          f"{np.linalg.norm(synth-real_obs)/np.linalg.norm(real_obs):.4f}"
          "   <- this is the noise the ceiling run does NOT have to fight")


if __name__ == "__main__":
    main()
