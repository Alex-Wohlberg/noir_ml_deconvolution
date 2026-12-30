"""
admm_psf_cond.py

PnP-ADMM deconvolution of val patches using a PSF-conditional diffusion prior.

    minimise  1/2 ||A x - b||^2  +  lambda * Psi(z)     s.t.  z - x = 0

    x^{k+1} = F^-1[ (conj(K) B + rho F(z^k - u^k)) / (|K|^2 + rho) ]   exact
    z^{k+1} = D(x^{k+1} + u^k ; y, psf)                    the prior
    u^{k+1} = u^k + x^{k+1} - z^{k+1}                      dual ascent

x, z, u all live in PHYSICAL IDEAL FLUX, because A is linear only there. The
denoiser wraps the asinh normalization around the model call.

The operator matches gen_psf_bank_data.py's forward model exactly:

    observed = Poisson[gain * (psf * truth) + sky] + N(0, sigma)

so this script pre-subtracts sky and divides by gain, leaving b = psf * x
plus noise. gain/sky come from the bank manifest when available (they are
recorded per variant) and are otherwise re-fit from the patch. Getting these
wrong does not produce an obvious failure -- it produces a plausible image
with the wrong flux scale -- so the values used are always printed.

Why the rho ridge matters structurally: gradient descent on 1/2||Ax-b||^2 with
a band-limited A amplifies exactly the frequencies the PSF suppressed. The
x-update here is a single exact Fourier solve whose denominator |K|^2 + rho is
bounded away from zero, so those modes are damped rather than amplified.

Usage
-----
    python admm_psf_cond.py \
        --ckpt /home/alex/noir_ml/global/ml-decon/checkpoints_psf_cond/best.pt \
        --data-dir data/f555_jitter/holdout/var_004 \
        --out-dir admm_psf_out/var_004 --n-patches 8

Outputs per patch: .npy (flux), .fits, and a 3-panel PNG
(observed | reconstruction | truth). Plus metrics.csv over the set.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from astropy.io import fits

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cond_sample_npy import concentration, find_peaks
from photometry_benchmark import run_catalogue, to_mag
from psf_cond_denoiser import (PlainConditionalDenoiser,
                               PsfConditionalDenoiser)
from red_pnp_deconvolve import TorchNorm

DTYPE = torch.float64


def fit_gain_sky(obs_flux, truth_flux, psf):
    """Least-squares observed ~ gain*(psf*truth) + sky over the patch stack.

    Same model gen_psf_bank_data.py rendered with. Used when no bank manifest
    records the values. Fitting on the PATCH INTERIOR only: a patch's border
    is missing the PSF flux that leaked in from outside its own cutout, which
    biases the gain low.
    """
    from scipy.signal import fftconvolve
    m = psf.shape[0] // 2 + 1
    pred, obs = [], []
    for i in range(len(truth_flux)):
        p = fftconvolve(truth_flux[i], psf, mode="same")
        pred.append(p[m:-m, m:-m].ravel())
        obs.append(obs_flux[i][m:-m, m:-m].ravel())
    pred = np.concatenate(pred)
    obs = np.concatenate(obs)
    A = np.vstack([pred, np.ones_like(pred)]).T
    gain, sky = np.linalg.lstsq(A, obs, rcond=None)[0]
    return float(gain), float(sky)


def photometry(recon, truth, nsigma=3.0, box=3, edge=1, radius=1.0):
    """Project-standard catalogue comparison.

    common_threshold=True is not optional here: it detects every image at the
    TRUTH's absolute cut while letting each subtract its OWN sky. Per-image
    thresholds let a solver that emits mostly zeros collapse its own sigma and
    award itself a deeper cut -- measured elsewhere in this repo at 1.57
    magnitudes of free depth.
    """
    t_flux, matched, r_flux, n_meas = run_catalogue(
        recon, truth, nsigma, box, edge, radius, common_threshold=True)
    n_real = int(matched.sum())
    n_true = int(len(t_flux))
    compl = n_real / max(n_true, 1)
    # Completeness alone is meaningless without the false count: buying real
    # sources with many more false ones is not an improvement.
    n_false = max(n_meas - n_real, 0)
    purity = n_real / max(n_meas, 1)
    ok = matched & np.isfinite(r_flux) & (r_flux > 0) & (t_flux > 0)
    dmag = (to_mag(r_flux[ok]) - to_mag(t_flux[ok])) if ok.any() else np.array([])
    return {"n_true": n_true, "n_real": n_real, "n_meas": n_meas,
            "n_false": n_false, "completeness": compl, "purity": purity,
            "dmag_med": float(np.median(dmag)) if dmag.size else float("nan"),
            "dmag_scatter": float(np.std(dmag)) if dmag.size else float("nan")}


def psf_otf(psf, shape, device):
    """Zero-pad a centred PSF to `shape` and FFT it, with the centre moved to
    index 0 so the transform carries no linear phase ramp (which would show up
    as a half-image translation of the reconstruction)."""
    p = np.asarray(psf, dtype=np.float64)
    p = p / p.sum()
    ph, pw = p.shape
    h, w = shape
    pad = np.zeros((h, w), dtype=np.float64)
    pad[:ph, :pw] = p
    pad = np.roll(pad, (-(ph // 2), -(pw // 2)), axis=(0, 1))
    return torch.fft.rfft2(torch.from_numpy(pad).to(device))


def admm(b, K, denoiser, y_z, psf_t, ideal_norm, iters, rho, lam,
         n_steps, t_max, t_min, eta, clamp, avg_last, seed):
    """b: (B,1,H,W) float64 observed in IDEAL-flux units (sky removed, gain
    divided out). K: OTF. Returns the reconstruction in ideal flux."""
    device = b.device
    B_f = torch.fft.rfft2(b)
    Kc = K.conj()
    K2 = (K.real ** 2 + K.imag ** 2)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    x = b.clone()
    z = b.clone()
    u = torch.zeros_like(b)
    # The ADMM denoising level. Matching sigma(t) to sqrt(lam/rho) is the
    # paper's heuristic for choosing the timestep from the splitting weights.
    sigma_z = float(np.sqrt(lam / rho))
    tail = []
    for k in range(iters):
        rhs = Kc * B_f + rho * torch.fft.rfft2(z - u)
        x = torch.fft.irfft2(rhs / (K2 + rho), s=b.shape[-2:])
        v = x + u
        z, t0 = denoiser.denoise(v, sigma_z, y_z, psf_t, ideal_norm,
                                 n_steps=n_steps, t_max=t_max, t_min=t_min,
                                 eta=eta, clamp=clamp, generator=gen)
        u = u + x - z
        if avg_last and k >= iters - avg_last:
            tail.append(z.clone())
    # The ADMM residuals never converge by construction here, so the iterates
    # keep bouncing; averaging the tail is a free variance reduction.
    return (torch.stack(tail).mean(0) if tail else z), t0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path,
                    help="PSF-conditional checkpoint "
                         "(train_psf_conditional_diffusion.py).")
    ap.add_argument("--cond-ckpt", type=Path,
                    help="ALTERNATIVE prior: a plain conditional checkpoint "
                         "with no PSF input (train_conditional_diffusion.py, "
                         "e.g. checkpoints_m32_normless). Everything else -- "
                         "solver, operator, thresholds, scoring -- is "
                         "identical, so the difference is attributable to the "
                         "prior alone.")
    ap.add_argument("--data-dir", type=Path, nargs="+", required=True,
                    help="dataset dir(s) with val_*.npy, psf.fits, norm.json")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--split", default="val", choices=["train", "val"])
    ap.add_argument("--n-patches", type=int, default=8)
    ap.add_argument("--iters", type=int, default=200,
                    help="ADMM outer iterations. Iterations dominate every "
                         "other knob and saturate around 200.")
    ap.add_argument("--rho", type=float, default=0.1)
    ap.add_argument("--lam", type=float, default=0.01)
    ap.add_argument("--n-steps", type=int, default=1,
                    help="denoiser chain length per outer iteration. 1 (bare "
                         "Tweedie) is the measured best cost/quality point; "
                         "beyond 4 changes nothing.")
    ap.add_argument("--t-max", type=int, default=75)
    ap.add_argument("--t-min", type=int, default=1)
    ap.add_argument("--eta", type=float, default=0.0)
    ap.add_argument("--clamp", type=float, nargs=2, default=(0.0, 1.0),
                    help="x0 clamp in NORMALIZED units. The asinh inverse is "
                         "explosive: normalized 1.2 is already a 14x flux "
                         "error and 2.0 overflows float32.")
    ap.add_argument("--avg-last", type=int, default=10)
    ap.add_argument("--psf", type=Path, default=None,
                    help="PSF file. Default: <data-dir>/psf.fits. Required for "
                         "dataset dirs that do not ship one (e.g. the ml-decon "
                         "m32_sim_* dirs -- use psf_m32sim_f555w.fits).")
    ap.add_argument("--gain", type=float, default=None,
                    help="override; default reads the bank manifest, else fits "
                         "observed ~ gain*(psf*truth)+sky from the patches")
    ap.add_argument("--sky", type=float, default=None)
    ap.add_argument("--nsigma", type=float, default=3.0,
                    help="detection threshold in sigma, applied at the TRUTH's "
                         "absolute cut for every image")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available()
                    else "cpu")
    args = ap.parse_args()

    if bool(args.ckpt) == bool(args.cond_ckpt):
        sys.exit("[setup] pass exactly one of --ckpt (PSF-conditional) or "
                 "--cond-ckpt (plain conditional).")
    device = torch.device(args.device)
    den = (PsfConditionalDenoiser(args.ckpt, device=device) if args.ckpt
           else PlainConditionalDenoiser(args.cond_ckpt, device=device))
    # Panels must name the prior that actually ran. A hardcoded label turns
    # every output directory into a potential misattribution the moment a
    # second prior is added.
    prior_label = "PSF-cond prior" if args.ckpt else "plain-cond prior (no PSF)"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for data_dir in args.data_dir:
        norm = json.loads((data_dir / "norm.json").read_text())
        obs_norm = TorchNorm(norm["observed"])
        # The denoiser's state domain is a property of the MODEL, not of the
        # directory being processed: it is whatever the network was trained to
        # emit. Taking it from the data dir breaks as soon as the dir's
        # "ideal" is something else -- m32_ef_v2_f555w stores l160 (a rival
        # deconvolution) under a LINEAR identity norm, so the dir's value
        # would hand the model raw flux where it expects asinh, silently.
        # The dir's own ideal norm is still used below, but only to decode the
        # reference array for scoring.
        ideal_norm = TorchNorm(den.ideal_norm_params)
        ref_norm = TorchNorm(norm["ideal"])
        if norm["ideal"] != den.ideal_norm_params:
            print(f"[{data_dir.name}] NOTE: dir's ideal norm differs from the "
                  f"checkpoint's; using the CHECKPOINT's for the denoiser "
                  f"state and the dir's only to decode the reference.")
        psf_path = args.psf or (data_dir / "psf.fits")
        if not psf_path.exists():
            sys.exit(f"[{data_dir.name}] no PSF at {psf_path}; pass --psf")
        psf = np.asarray(fits.getdata(psf_path), dtype=np.float64)

        obs_z = np.load(data_dir / f"{args.split}_observed.npy")
        ideal_z = np.load(data_dir / f"{args.split}_ideal.npy")
        n = min(args.n_patches, len(obs_z))
        obs_z = torch.from_numpy(obs_z[:n]).to(device).to(DTYPE)
        ideal_z = torch.from_numpy(ideal_z[:n]).to(device).to(DTYPE)

        # gain/sky: the generator recorded them per variant.
        gain, sky, src = args.gain, args.sky, "cli"
        if gain is None or sky is None:
            man = data_dir.parent.parent / "bank_manifest.csv"
            if man.exists():
                for r in csv.DictReader(man.open()):
                    if r["name"] == data_dir.name:
                        # "scale" is the PSF's SIZE factor; it was read as the
                        # gain until 2026-12-29. Old manifests have no gain.
                        if gain is None and not r.get("gain"):
                            raise SystemExit(f"{man} has no gain column "
                                "(made before 2026-12-29): pass --gain")
                        gain = float(r["gain"]) if gain is None else gain
                        sky = float(r["sky"]) if sky is None else sky
                        src = "bank_manifest.csv"
                        break
        obs_flux = obs_norm.inverse(obs_z)
        truth_flux = ref_norm.inverse(ideal_z)

        # TRANSCODE THE CONDITIONING CHANNEL INTO THE CHECKPOINT'S DOMAIN.
        #
        # The stored *_observed.npy is asinh-encoded under the DIRECTORY's fit,
        # which is only the domain the network trained in when the two fits
        # agree. They routinely do not: the Vista bank the checkpoint was
        # trained on fit median 86.44/beta 89.74, while both the locally
        # regenerated f555_jitter and m32_sim_f555w fit median 362-385. Under
        # those maps the SAME pixel value means very different fluxes --
        #
        #   z=0.1 -> 92 flux (checkpoint) vs 221-261 (dirs)   2.4-2.8x
        #   z=0.7 -> 11417                vs 4559-7923       0.4-0.7x
        #
        # i.e. a compressive distortion that reads the background as ~2.5x too
        # bright and bright stars as ~2x too faint. Passing the array through
        # untouched is silent -- the model runs, the images look plausible, and
        # the photometry comes out magnitude-dependently wrong, which is
        # exactly the +0.55 dmag / 1.57 flux-ratio / 4096-false-source profile
        # measured on m32_sim_f555w. Decoding to flux and re-encoding under the
        # checkpoint's own fit costs nothing and removes the whole class.
        if norm["observed"] != den.obs_norm_params:
            cond_z = TorchNorm(den.obs_norm_params).forward(obs_flux)
            print(f"[{data_dir.name}] TRANSCODE: dir's observed norm differs "
                  f"from the checkpoint's; re-encoding the conditioning "
                  f"channel into the checkpoint's domain "
                  f"(median {norm['observed'].get('median')} -> "
                  f"{den.obs_norm_params.get('median')}). Background z "
                  f"{float(obs_z.median()):.4f} -> {float(cond_z.median()):.4f}.")
        else:
            cond_z = obs_z
        if gain is None or sky is None:
            fg, fs = fit_gain_sky(obs_flux.cpu().numpy()[:, 0],
                                  truth_flux.cpu().numpy()[:, 0], psf)
            gain = fg if gain is None else gain
            sky = fs if sky is None else sky
            src = "fitted from patches"
        # b = (observed - sky)/gain  =>  b = psf * truth + noise'
        b = (obs_flux - sky) / gain
        K = psf_otf(psf, b.shape[-2:], device)

        print(f"\n[{data_dir.name}] {n} {args.split} patches  "
              f"gain={gain:.5g} sky={sky:.5g} ({src})")
        print(f"  b     flux [{b.min():.4g}, {b.max():.4g}]  mean {b.mean():.4g}")
        print(f"  truth flux [{truth_flux.min():.4g}, {truth_flux.max():.4g}]  "
              f"mean {truth_flux.mean():.4g}")

        recon, t0 = admm(b, K, den, cond_z, den.prepare_psf(psf, batch=n),
                         ideal_norm, args.iters, args.rho, args.lam,
                         args.n_steps, args.t_max, args.t_min, args.eta,
                         tuple(args.clamp), args.avg_last, args.seed)
        print(f"  denoiser timestep t0={t0}  (sigma_z={np.sqrt(args.lam/args.rho):.4g})")

        r = recon.cpu().numpy()[:, 0]
        t = truth_flux.cpu().numpy()[:, 0]
        o = b.cpu().numpy()[:, 0]

        # Concentration is measured at the TRUTH's peaks for both images, so
        # the two are scored on the same sources rather than each grading
        # itself on whatever it happens to have produced.
        peaks = find_peaks(t)
        c_t, c_r, c_o = (concentration(t, peaks), concentration(r, peaks),
                         concentration(o, peaks))
        fr = float(r.sum() / t.sum())
        print(f"  concentration  truth {c_t:.3f}  recon {c_r:.3f}  "
              f"observed {c_o:.3f}")
        print(f"  total flux ratio recon/truth {fr:.3f}   "
              f"peak ratio {float(r.max()/t.max()):.3f}")

        ph = photometry(r, t, nsigma=args.nsigma)
        # Truth-scored-against-itself is a WIRING CHECK, not the confusion
        # ceiling: with one shared threshold for the input list and the
        # detection pass it is 100% by construction, so anything less means
        # the detection/matching path is broken. The real confusion ceiling is
        # a different measurement (input list cut deeper than the detection
        # pass) and is NOT what this number reports.
        chk = photometry(t, t, nsigma=args.nsigma)
        print(f"  photometry @ {args.nsigma:g}sigma (truth's cut): "
              f"completeness {ph['completeness']:.1%} "
              f"(self-check truth-vs-truth {chk['completeness']:.1%}, "
              f"must be 100%)")
        print(f"    real {ph['n_real']}  false {ph['n_false']}  "
              f"measured {ph['n_meas']}  purity {ph['purity']:.1%}  "
              f"of {ph['n_true']} truth sources")
        print(f"    dmag median {ph['dmag_med']:+.3f}  "
              f"scatter {ph['dmag_scatter']:.3f}  "
              f"(matched detections only -- selection-coupled to completeness, "
              f"so compare only at matched completeness)")

        sub = args.out_dir / data_dir.name
        sub.mkdir(parents=True, exist_ok=True)
        np.save(sub / "recon_flux.npy", r)
        np.save(sub / "truth_flux.npy", t)
        np.save(sub / "observed_flux.npy", o)
        for i in range(n):
            fits.PrimaryHDU(r[i].astype(np.float32)).writeto(
                sub / f"patch_{i:03d}_recon.fits", overwrite=True)
            fig, ax = plt.subplots(1, 3, figsize=(11, 3.9))
            # One stretch across all three panels: per-panel scaling would
            # make a flux error look like a good reconstruction.
            hi = float(np.percentile(t[i], 99.8)) or 1.0
            for a, img, ttl in ((ax[0], o[i], "observed (deconvolved input)"),
                                (ax[1], r[i], f"ADMM + {prior_label}"),
                                (ax[2], t[i], "truth")):
                a.imshow(np.arcsinh(img / (0.1 * hi)), cmap="magma",
                         vmin=0, vmax=np.arcsinh(hi / (0.1 * hi)))
                a.set_title(ttl, fontsize=9)
                a.axis("off")
            fig.suptitle(f"{data_dir.name}  patch {i}", fontsize=10)
            fig.tight_layout()
            fig.savefig(sub / f"patch_{i:03d}.png", dpi=110)
            plt.close(fig)

        rows.append({"dir": data_dir.name, "n": n, "gain": gain, "sky": sky,
                     "t0": t0, "conc_truth": c_t, "conc_recon": c_r,
                     "conc_observed": c_o, "flux_ratio": fr,
                     "peak_ratio": float(r.max() / t.max()),
                     "completeness": ph["completeness"],
                     "selfcheck": chk["completeness"],
                     "n_real": ph["n_real"], "n_false": ph["n_false"],
                     "purity": ph["purity"], "dmag_med": ph["dmag_med"],
                     "dmag_scatter": ph["dmag_scatter"]})

    with open(args.out_dir / "metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n[done] wrote {args.out_dir}")


if __name__ == "__main__":
    main()
