"""
probe_m32_denoisers.py

Acceptance test for BOTH priors on m32, run before any ADMM solve. A prior
that fails these two tests cannot help a solver, and the failure is far easier
to read here than inside 200 ADMM iterations.

  IDENTITY   D(truth) ~ truth.  A denoiser at low sigma must leave a clean
             star field alone: flux ratio ~ 1, concentration unchanged. Both
             checkpoints were trained with an explicit identity term
             (identity_frac 0.15) so this is a property they were taught, and
             its failure on m32 measures domain transfer directly.
  SHARPENING D(blurry) must move concentration UP. If it does not, the prior
             contributes nothing to a deconvolution loop and every gain in the
             solve is the data term's.

For the unconditional prior it also sweeps the flux scale s, which is the one
free constant in the m32 -> flat_cnn domain map (see flat_prior.py). The
sweep is the empirical check on the anchor argument in
m32_prior_domain_check.py.

Run:
    python probe_m32_denoisers.py
    python probe_m32_denoisers.py --n 16 --steps 4
"""
import argparse
import json
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/alex/noir_ml/mycode")
from red_pnp_deconvolve import TorchNorm, load_checkpoint, load_kernel, make_otf  # noqa: E402
from admm_diffusion_deconvolve import diffusion_denoise, sigma_of_t  # noqa: E402
from train_conditional_diffusion import cosine_alpha_bar  # noqa: E402
from cond_sample_npy import find_peaks, concentration  # noqa: E402
from flat_prior import FlatPrior  # noqa: E402

DATA = "/home/alex/noir_ml/global/ml-decon/data/m32_klong_nosky"
COND = ("/home/alex/noir_ml/global/ml-decon/"
        "checkpoints_cond_diffusion_npy_m32/best.pt")
FLAT = "/home/alex/noir_ml/mycode/checkpoints/flat_cnn_stars_v3_best.pt"
FLAT_TR = "/home/alex/noir_ml/mycode/checkpoints/flat_cnn_stars_v3_transform.json"
PSF = "/home/alex/noir_ml/mycode/psf_klong_epsf.fits"
TRAIN_SHARP_MEAN = 9.8058e-06
GAIN = 0.812


def stats(out, ref, peaks):
    o = out.cpu().numpy()[:, 0]
    r = ref.cpu().numpy()[:, 0]
    return (float(o.sum() / max(r.sum(), 1e-30)),
            concentration(o, peaks),
            float(np.sqrt(((o - r) ** 2).mean())),
            100.0 * float((o <= 0).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8, help="patches")
    ap.add_argument("--steps", type=int, default=4, help="chain steps")
    ap.add_argument("--ts", default="1,5,20,50,75")
    args = ap.parse_args()
    dev = torch.device("cpu")
    DT = torch.float64
    ts = [int(t) for t in args.ts.split(",")]

    # ---------------- data, in flux ----------------
    n = json.load(open(f"{DATA}/norm.json"))
    dir_obs, dir_ide = TorchNorm(n["observed"]), TorchNorm(n["ideal"])
    o = np.load(f"{DATA}/val_observed.npy")
    i = np.load(f"{DATA}/val_ideal.npy")
    b = dir_obs.inverse(torch.from_numpy(o[:args.n]).to(DT))
    truth = dir_ide.inverse(torch.from_numpy(i[:args.n]).to(DT))
    field_mean = float(dir_obs.inverse(
        torch.from_numpy(o[::max(1, len(o) // 512)]).to(DT)).mean())
    peaks = find_peaks(truth.cpu().numpy()[:, 0])
    c_truth = concentration(truth.cpu().numpy()[:, 0], peaks)
    c_blur = concentration(b.cpu().numpy()[:, 0], peaks)
    print(f"[data] {args.n} val patches of {DATA.split('/')[-1]}   "
          f"concentration: truth {c_truth:.3f}, observed {c_blur:.3f}   "
          f"flux(obs)/flux(truth) {float(b.sum() / truth.sum()):.3f}")

    # the same chain settings the ADMM z-update uses
    kw = dict(n_steps=args.steps, eta=0.0, renoise=True)
    gen = torch.Generator(device=dev).manual_seed(0)

    # ---------------- conditional ----------------
    model, T, ck = load_checkpoint(COND, dev, weights="ema", dtype=torch.float32)
    abar = cosine_alpha_bar(T, dtype=DT).to(dev)
    sig = sigma_of_t(abar)
    ck_obs = TorchNorm(ck["dataset_norm"]["observed"])
    ck_ide = TorchNorm(ck["dataset_norm"]["ideal"])
    y_z = ck_obs.forward(b)

    print("\n=== CONDITIONAL (m32-trained, checkpoints_cond_diffusion_npy_m32) ===")
    print("  input      t  sigma(t)   flux_out/in   conc      rmse    floor%")
    for tag, src, ref in (("truth ", truth, truth), ("observed", b, truth)):
        for t in ts:
            out, _ = diffusion_denoise(
                model, src, y_z, float(sig[t]), args.steps, abar, sig, ck_ide,
                t_max=t, t_min=t, guidance=1.0,
                has_null=float(ck.get("p_uncond") or 0) > 0,
                generator=gen, clamp=(0.0, 1.0), renoise=True)
            fr, c, rm, fl = stats(out, src, peaks)
            print(f"  D({tag}) {t:4d}  {float(sig[t]):7.4f}   {fr:9.3f}   "
                  f"{c:6.3f}  {rm:8.4f}  {fl:6.2f}"
                  + ("   <- identity test" if tag == "truth " and t == ts[0]
                     else ("   <- sharpening test" if tag == "observed" and t == ts[0] else "")))

    # ---------------- unconditional ----------------
    s_auto = TRAIN_SHARP_MEAN / (field_mean / GAIN)
    s_oracle = (np.percentile(np.load("/home/alex/noir_ml/mycode/patches/"
                                      "sharp_patches.npy", mmap_mode="r")[:4000], 99.9)
                / np.percentile(truth.cpu().numpy(), 99.9))
    print(f"\n=== UNCONDITIONAL (m31-trained, flat_cnn_stars_v3_best) ===")
    print(f"  scale candidates: auto(mean-flux) {s_auto:.4g}, "
          f"oracle(truth p99.9) {s_oracle:.4g}")
    for s in (s_auto, s_oracle, s_auto * 0.25, s_auto * 4):
        prior = FlatPrior(FLAT, FLAT_TR, flux_scale=s, device=dev,
                          verbose=(s == s_auto))
        print(f"\n  --- s = {s:.4g}"
              + ("  [auto]" if s == s_auto else
                 "  [oracle]" if s == s_oracle else "")
              + " ---")
        print("  input      t  sigma(t)   flux_out/in   conc      rmse    floor%")
        for tag, src in (("truth ", truth), ("observed", b)):
            for t in ts:
                out, _ = prior.denoise(src, 0.0, args.steps, t_max=t, t_min=t,
                                       eta=0.0, generator=gen, renoise=True)
                fr, c, rm, fl = stats(out, src, peaks)
                print(f"  D({tag}) {t:4d}  {float(prior.sigmas[t]):7.4f}   "
                      f"{fr:9.3f}   {c:6.3f}  {rm:8.4f}  {fl:6.2f}")

    print(f"\n  reference: truth concentration {c_truth:.3f}, "
          f"observed {c_blur:.3f}. A prior that helps must push D(observed)'s "
          f"concentration toward the former and keep D(truth) at flux ratio 1.")


if __name__ == "__main__":
    main()
