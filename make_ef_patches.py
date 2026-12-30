"""
make_ef_patches.py

Build a patch dataset from the OTHER m32 frame -- m32b_phase_v2ef.fits -- so
the Klong-trained conditional prior can be pointed at it, and so the result can
be set beside m32b_phase_v2l160.fits.

READ THIS BEFORE USING THE OUTPUT
---------------------------------
**There is no truth here.** ef is real data and l160 is somebody else's
deconvolution of it (Lucy-Richardson, 160 iterations, by the look of the name).
The dataset this script writes stores l160 in the `val_ideal.npy` slot because
that is the slot admm_diffusion_deconvolve.py reads, and every metric computed
against it is therefore **AGREEMENT WITH A RIVAL RECONSTRUCTION, NOT ACCURACY.**
A number like "flux_ratio 1.02" here means "we put down as much flux as l160
did", which is a statement about l160 as much as about us. meta.json repeats
this and the run banner prints it.

What is actually known about the pair (measured, not assumed):

    ef = 17.83 * (psf_m32_epsf * l160) + (-1.3)

fitted on 128 px block means over the full 2048^2 frame: block residual 0.0014,
full-pixel residual 0.168. Two things follow.

  * `psf_m32_epsf.fits` is the right operator for THIS frame. The other two
    ePSFs in the tree give pixel residuals of 0.39 -- they belong to Klong.
    (m32b_psf_v2.fits remains unusable: 40.75% negative pixels.)
  * **The additive sky is ZERO here**, unlike the Klong/m3201newK pairing where
    it runs to +0.05 per patch. l160 is a full deconvolved IMAGE that still
    contains M32's diffuse light, whereas m3201newK is a catalogue rendering
    that does not. The entire ef/l160 offset is the multiplicative 17.83.
    Which sky you should put in the forward model therefore depends on what
    you want x to BE, and the two options are not interchangeable:
        --sky auto : x is a sparse source field, the diffuse light is
                     subtracted as a per-patch pedestal. Matches what the
                     prior was trained to produce.
        --sky 0    : x is a full image including the diffuse light, i.e.
                     l160-like. Matches what we are comparing against.

Normalization: a foreign frame has no paired ideal, so gen_data.py's
gain/sky fit is unavailable and the background-statistics match is used
instead (see match_flux_distribution in admm_diffusion_deconvolve.py):
sigma-clipped median and std of ef are mapped onto the checkpoint's observed
median and beta. That is the transform the conditioning has to land in for the
prior to be in distribution, and the script prints the resulting z-histogram
against the training one so an out-of-distribution run is visible up front.

Usage:
    python make_ef_patches.py                       # defaults below
    python make_ef_patches.py --region 768:1280,768:1280 --patch 64 --stride 64
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from astropy.io import fits
from astropy.stats import sigma_clipped_stats

import sys
sys.path.insert(0, "/home/alex/noir_ml/mycode")
from red_pnp_deconvolve import TorchNorm, load_kernel, make_otf  # noqa: E402

# The ef/l160 FITS moved up a level on 2026-08-20 (data/m32/ became a dataset
# directory). Look in both places rather than hardcoding whichever is current.
def _find(name):
    for d in ("/home/alex/noir_ml/global/ml-decon/data",
              "/home/alex/noir_ml/global/ml-decon/data/m32"):
        if (Path(d) / name).exists():
            return Path(d) / name
    raise SystemExit(f"cannot find {name} under ml-decon/data or data/m32")
CKPT = ("/home/alex/noir_ml/global/ml-decon/"
        "checkpoints_cond_diffusion_npy_m32/best.pt")
PSF = "/home/alex/noir_ml/mycode/psf_m32_epsf.fits"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", default="768:1280,768:1280",
                    help="Y0:Y1,X0:X1 of the ef frame to cut from")
    ap.add_argument("--patch", type=int, default=64)
    ap.add_argument("--stride", type=int, default=64,
                    help="64 = non-overlapping, so the patches tile the region "
                         "exactly and can be mosaicked back for display")
    ap.add_argument("--out", default="/home/alex/noir_ml/global/ml-decon/"
                                     "data/m32_ef_l160")
    ap.add_argument("--matched-reference", action="store_true", default=False,
                    help="fold the constant offset into the stored l160 "
                         "reference, i.e. store a*G*l160 + sky_const instead "
                         "of a*G*l160. Because psf*const = const for a "
                         "unit-sum kernel this makes the pair satisfy "
                         "ef_flux = psf * ideal EXACTLY, which is what "
                         "evaluation/photometry_benchmark.py's step-1 scaling "
                         "check tests. Without it that check reads 0.30 -- not "
                         "a reconstruction error but the diffuse-light "
                         "pedestal, which l160 carries and the normalized ef "
                         "has had centred away. The reference then has a "
                         "negative background, as any background-subtracted "
                         "image does.")
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--psf", default=PSF,
                    help="forward operator. Both the ef->l160 gain fit and "
                         "sky_const depend on it, so it must be the SAME "
                         "kernel the solve will use. Default is the ePSF for "
                         "backwards compatibility; psf_m32_v2_centred.fits is "
                         "the original (better: 0.1607 vs 0.1682).")
    args = ap.parse_args()
    ys, xs = args.region.split(",")
    y0, y1 = (int(v) for v in ys.split(":"))
    x0, x1 = (int(v) for v in xs.split(":"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ef = fits.getdata(_find("m32b_phase_v2ef.fits")).astype(np.float64).squeeze()
    l160 = fits.getdata(_find("m32b_phase_v2l160.fits")).astype(np.float64).squeeze()
    if ef.shape != l160.shape:
        raise SystemExit(f"shape mismatch {ef.shape} vs {l160.shape}")

    # ---- the measured relation between the two frames --------------------
    H, W = ef.shape
    K = make_otf(load_kernel(args.psf), (H, W), torch.device("cpu"))
    Al = torch.fft.irfft2(K * torch.fft.rfft2(torch.from_numpy(l160)[None, None]),
                          s=(H, W)).numpy()[0, 0]
    bl = 128
    nb = H // bl
    om = ef[:nb * bl, :nb * bl].reshape(nb, bl, nb, bl).mean((1, 3)).ravel()
    tm = Al[:nb * bl, :nb * bl].reshape(nb, bl, nb, bl).mean((1, 3)).ravel()
    G, sky_raw = np.linalg.lstsq(np.stack([tm, np.ones_like(tm)], 1), om,
                                 rcond=None)[0]
    pix_res = np.linalg.norm(ef - (G * Al + sky_raw)) / np.linalg.norm(ef)
    print(f"[pair] ef = {G:.4f} * ({Path(args.psf).name} * l160) + {sky_raw:.4f}   "
          f"(full-pixel residual {pix_res:.4f})")

    # ---- background-statistics match into the checkpoint's observed domain --
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    onp = ck["dataset_norm"]["observed"]
    obs_norm = TorchNorm(onp)
    _, med_ef, std_ef = sigma_clipped_stats(ef, sigma=3.0, maxiters=5)
    a = float(onp["beta"]) / float(std_ef)
    c = float(onp["median"])
    print(f"[norm] ef sigma-clipped median {med_ef:.4f} std {std_ef:.4f}  ->  "
          f"checkpoint median {c:.6g} beta {onp['beta']:.6g}   scale a={a:.6g}")
    # flux = a*(ef - med_ef) + c, so with x_ref = a*G*l160 the forward model in
    # this domain is  flux = (psf * x_ref) + sky_const,  gain 1.
    sky_const = c - a * float(med_ef) + a * float(sky_raw)
    print(f"[norm] in the normalized domain: flux = (psf * x) + sky, with "
          f"gain 1 and sky_const = {sky_const:.6g}")
    print(f"[norm]   --sky {sky_const:.6g}  reconstructs an l160-LIKE x "
          f"(diffuse light included)")
    print(f"[norm]   --sky auto        reconstructs a SPARSE x "
          f"(diffuse light removed as a per-patch pedestal)")

    ef_flux = a * (ef - float(med_ef)) + c
    ref_flux = a * G * l160                       # l160 in the same flux domain
    if args.matched_reference:
        ref_flux = ref_flux + sky_const
        print(f"[norm] --matched-reference: stored ideal = a*G*l160 + "
              f"{sky_const:.6g}, so ef_flux = psf * ideal exactly")

    # ---- cut the patches --------------------------------------------------
    P, S = args.patch, args.stride
    obs, ref, corners = [], [], []
    for yy in range(y0, y1 - P + 1, S):
        for xx in range(x0, x1 - P + 1, S):
            obs.append(ef_flux[yy:yy + P, xx:xx + P])
            ref.append(ref_flux[yy:yy + P, xx:xx + P])
            corners.append((yy, xx))
    obs = np.stack(obs)[:, None]
    ref = np.stack(ref)[:, None]
    print(f"[cut]  {len(obs)} patches of {P}x{P} (stride {S}) from "
          f"[{y0}:{y1},{x0}:{x1}]")

    # observed is stored ENCODED, exactly as gen_data does, because that is
    # what the solver's dataset path expects and what the network conditions on
    z = obs_norm.forward(torch.from_numpy(obs)).numpy().astype(np.float32)
    # the l160 reference is stored in FLUX, with an identity ("linear") norm,
    # so nothing re-stretches a rival reconstruction on the way in or out
    ref32 = ref.astype(np.float32)

    np.save(out / "val_observed.npy", z)
    np.save(out / "val_ideal.npy", ref32)
    np.save(out / "train_observed.npy", z[:1])     # placeholder, unused
    np.save(out / "train_ideal.npy", ref32[:1])
    (out / "norm.json").write_text(json.dumps({
        "observed": onp,
        "ideal": {"method": "linear", "lo": 0.0, "hi": 1.0},
    }, indent=2))
    (out / "meta.json").write_text(json.dumps({
        "WARNING": "val_ideal.npy is m32b_phase_v2l160.fits, a RIVAL "
                   "DECONVOLUTION, not a truth. Metrics against it measure "
                   "agreement with l160, not accuracy.",
        "observed_fits": str(_find("m32b_phase_v2ef.fits")),
        "reference_fits": str(_find("m32b_phase_v2l160.fits")),
        "psf": str(Path(args.psf).resolve()),
        "region": [y0, y1, x0, x1], "patch": P, "stride": S,
        "ef_to_l160": {"gain": float(G), "sky": float(sky_raw),
                       "pixel_residual": float(pix_res)},
        "normalization": {"method": "background-statistics match",
                          "ef_clipped_median": float(med_ef),
                          "ef_clipped_std": float(std_ef),
                          "scale_a": a, "target_median": c,
                          "target_beta": float(onp["beta"]),
                          "sky_const_for_l160_like_x": float(sky_const)},
        "corners": corners,
    }, indent=2))

    # ---- is the prior in distribution? ------------------------------------
    q = [1, 50, 99, 99.9, 100]
    print("[check] conditioning z percentiles 1/50/99/99.9/100: "
          + " ".join(f"{v:.4f}" for v in np.percentile(z, q)))
    kl = np.load("/home/alex/noir_ml/global/ml-decon/data/m32_klong_nosky/"
                 "val_observed.npy", mmap_mode="r")
    print("[check]   Klong val_observed (what it trained on): "
          + " ".join(f"{v:.4f}" for v in np.percentile(np.asarray(kl[::8]), q)))
    print(f"\nwrote {out}/  ({len(obs)} patches)")
    print("Run it with, e.g.:")
    print(f"  python admm_diffusion_deconvolve.py --prior cond \\\n"
          f"    --ckpt {args.ckpt} \\\n"
          f"    --data-dir {out} --split val --indices 0:{len(obs)} \\\n"
          f"    --psf-file {PSF} --split-norms --sky auto \\\n"
          f"    --iters 200 --denoise-steps 4 --rho 0.1 --rho-scale 1.05 "
          f"--lam 0.01 --eta 0.0 --renoise --t-min 1 --t-max 75")


if __name__ == "__main__":
    main()
