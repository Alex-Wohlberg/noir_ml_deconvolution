#!/usr/bin/env python
"""Re-derive (G, sky) without the block-mean smoothing, then re-run the flux-sum test.

THE CHAIN, from make_band_patches.py:

    G, sky_raw = lstsq( obs ~ G*(psf*reference) + 1 )      on 128x128 BLOCK MEANS
    a          = beta_ckpt / std_obs ,  c = median_ckpt
    sky_sparse = c - a*med_o + a*sky_raw + a*G*med_ref     <- the solver's --sky

and the flux-sum constraint the solver's output is then judged against is

    sum(x) = sum(obs_flux) - N*sky_sparse .

THE SUSPECTED ARTIFACT.  128x128 block means average 16384 pixels, which almost
entirely removes the point sources -- so the fit is driven by the diffuse light.
If that biases G LOW, the intercept sky_raw absorbs the difference and comes out
HIGH; a too-high sky lowers the demand and manufactures an apparent flux excess.
This is band-asymmetric in the right direction: refitting G on bright pixels was
measured to move it 0.0817 mag in F435W against 0.0420 in F555W.

So: refit (G, sky) at several degrees of smoothing, propagate each through the
SAME normalisation, and see whether the F435W excess survives.  Nothing here is
a free parameter -- every arm of the comparison uses the identical downstream
arithmetic, only the (G, sky) estimator changes.
"""
import json
from pathlib import Path

import numpy as np
import torch
from astropy.io import fits
from astropy.stats import sigma_clipped_stats

ML = Path("/home/alex/noir_ml/global/ml-decon")
RUN = Path("/home/alex/noir_ml/results/cmd_fullframe")
PREFIX = {"joint": {"f435w": "m32_fullj", "f555w": "m32_fullj"},
          "matched": {"f435w": "m32_fullbm", "f555w": "m32_full"}}
# arm label -> (dataset prefix key, run directory under results/cmd_fullframe).
# The t_max 2x2 re-uses the SAME datasets, so only the run dir changes.
ARMS = {
    "joint":           ("joint",   "cmd_bands_full_joint"),
    "matched":         ("matched", "cmd_bands_full_matched"),
    "joint_t75":       ("joint",   "cmd_bands_full_joint_t75"),
    "matched_t188":    ("matched", "cmd_bands_full_matched_t188"),
}


def find(name):
    for c in (ML / name, ML / "data" / name, ML / "data/m32" / name,
              ML / "data/m32_sim" / name, ML / "data/m32_l640" / name,
              ML / "data/m32_l160" / name, Path("/home/alex/noir_ml/mycode") / name,
              Path(name)):
        if c.exists():
            return c
    raise SystemExit(f"cannot find {name}")


def load2d(p):
    with fits.open(p) as hd:
        for h in hd:
            if h.data is not None and h.data.ndim == 2:
                return np.asarray(h.data, np.float64)
    raise SystemExit(p)


def conv_fft(img, psf):
    H, W = img.shape
    k = np.zeros((H, W))
    ph, pw = psf.shape
    k[:ph, :pw] = psf / psf.sum()
    k = np.roll(k, (-(ph // 2), -(pw // 2)), axis=(0, 1))
    return np.real(np.fft.ifft2(np.fft.fft2(img) * np.fft.fft2(k)))


def fit_G_sky(obs, model, block=None, top_frac=None):
    """lstsq obs ~ G*model + sky, optionally on block means or on bright pixels."""
    if block:
        H = (obs.shape[0] // block) * block
        W = (obs.shape[1] // block) * block
        nb, mb = H // block, W // block
        o = obs[:H, :W].reshape(nb, block, mb, block).mean((1, 3)).ravel()
        t = model[:H, :W].reshape(nb, block, mb, block).mean((1, 3)).ravel()
    else:
        o, t = obs.ravel(), model.ravel()
        if top_frac:
            k = int(top_frac * t.size)
            idx = np.argpartition(t, -k)[-k:]
            o, t = o[idx], t[idx]
    G, s = np.linalg.lstsq(np.stack([t, np.ones_like(t)], 1), o, rcond=None)[0]
    return float(G), float(s)


def main():
    print("=" * 86)
    print("RE-DERIVED (G, sky) AND THE FLUX-SUM TEST")
    print("=" * 86)

    for band in ("f435w", "f555w"):
        # the frames are shared between arms; fit once per band
        meta0 = json.loads((ML / f"data/{PREFIX['joint'][band]}_{band}"
                            / "meta.json").read_text())
        obs = load2d(find(Path(meta0["observed_fits"]).name))
        ref = load2d(find(Path(meta0["reference_fits"]).name))
        psf = load2d(find(Path(meta0["psf"]).name))
        model = conv_fft(ref, psf)
        _, med_o, std_o = sigma_clipped_stats(obs, sigma=3.0, maxiters=5)

        print(f"\n{'='*86}\nBAND {band}   obs={Path(meta0['observed_fits']).name}"
              f"   psf neg frac={abs(psf[psf<0].sum())/np.abs(psf).sum():.4f}")
        print(f"  observed clipped median {med_o:.4f}  std {std_o:.4f}")

        estimators = [
            ("128x128 block means (INCUMBENT)", dict(block=128)),
            ("32x32 block means",               dict(block=32)),
            ("8x8 block means",                 dict(block=8)),
            ("per-pixel, all",                  dict()),
            ("per-pixel, top 5%  of model",     dict(top_frac=0.05)),
            ("per-pixel, top 1%  of model",     dict(top_frac=0.01)),
            ("per-pixel, top 0.1% of model",    dict(top_frac=0.001)),
        ]
        fits_ = {}
        print(f"\n  {'estimator':34s} {'G':>9} {'sky_raw':>10} "
              f"{'dmag(G)':>9} {'resid':>8}")
        for name, kw in estimators:
            G, s = fit_G_sky(obs, model, **kw)
            r = np.linalg.norm(obs - (G * model + s)) / np.linalg.norm(obs)
            fits_[name] = (G, s)
            G0 = fits_["128x128 block means (INCUMBENT)"][0]
            print(f"  {name:34s} {G:9.4f} {s:10.4f} "
                  f"{-2.5*np.log10(G/G0):+9.4f} {r:8.4f}")

        # ---- propagate each (G, sky) through the identical downstream math --
        for arm, (pkey, rundir) in ARMS.items():
            d = ML / f"data/{PREFIX[pkey][band]}_{band}"
            recf = RUN / rundir / band / "val_recon.npy"
            if not d.exists() or not recf.exists():
                print(f"\n  --- {arm} {band}: SKIPPED (no {recf.name} under "
                      f"{rundir}) -- run it and re-run this script")
                continue
            nz = json.loads((d / "meta.json").read_text())["normalization"]
            norm = json.loads((d / "norm.json").read_text())
            cfg = json.loads((RUN / rundir / band / "chunk_0000"
                              / "config.json").read_text())
            a, c = float(nz["scale_a"]), float(norm["observed"]["median"])
            med_r = float(nz["reference_clipped_median_region"])

            on = norm["observed"]
            s_ = (np.load(d / "val_observed.npy")[:, 0].astype(np.float64)
                  * (on["hi_s"] - on["lo_s"]) + on["lo_s"])
            obs_flux = on["beta"] * np.sinh(s_) + on["median"]
            rec = np.load(recf)
            rec = (rec[:, 0] if rec.ndim == 4 else rec).astype(np.float64)
            n = min(len(obs_flux), len(rec))
            obs_flux, rec = obs_flux[:n], rec[:n]
            N = obs_flux[0].size
            obs_tot = obs_flux.sum(axis=(1, 2))
            rec_tot = rec.sum(axis=(1, 2))

            print(f"\n  --- {arm} {band}: flux-sum ratio under each (G, sky)"
                  f"   [solver used --sky {float(cfg['sky']):.3f}]")
            print(f"      {'estimator':34s} {'--sky':>10} {'sum/demand':>11} "
                  f"{'dmag':>8}")
            for name, (G, s) in fits_.items():
                sky_sparse = c - a * med_o + a * s + a * G * med_r
                ratio = np.median(rec_tot / (obs_tot - N * sky_sparse))
                print(f"      {name:34s} {sky_sparse:10.3f} {ratio:11.4f} "
                      f"{-2.5*np.log10(ratio):+8.4f}")


if __name__ == "__main__":
    main()
