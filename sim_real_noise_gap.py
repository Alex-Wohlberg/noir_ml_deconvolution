#!/usr/bin/env python3
"""How far is the m32 simulator's noise from the real frame's, per band?

WHY THIS EXISTS, AND WHY THE EARLIER NUMBER IS NOT ENOUGH
---------------------------------------------------------
The recorded gap ("F435W sim 33-49% low, F555W 8-12% low") came from comparing
whole-frame sigma-clipped sigmas. That conflates three different things:

  1. the true pixel noise (photon + read),
  2. the SKY LEVEL, since the photon term scales with it, and
  3. CONFUSION -- unresolved sources, which are signal, not noise, and which
     the sim and the real frame have in different amounts.

and it compares two frames with *different* estimators applied to each. This
script fixes all of that by applying ONE estimator to all four frames and
reporting noise as a function of local background level, so the sky difference
is divided out rather than absorbed.

UNITS, checked before anything else: all four frames are BUNIT=ELECTRONS,
EXPTIME=1279, 2048^2, with sky within 4-8% of each other. They are directly
comparable. (The sim's *effective* exposure is 45000/80000 s -- CLAUDE.md 6.1 --
but the written frames are already scaled to the real frame's convention. The
measured sky levels confirm it; do not re-scale.)

THE THREE MEASUREMENTS
----------------------
A. PHOTON TRANSFER CURVE. Bin pixels by their local background and take the
   nMAD of the residual about it. Fitting Var = mu/g + sigma_read^2 returns the
   simulator's two actual knobs. nMAD, not std, because in a crowded field the
   residual's positive tail is stars.

B. NOISE AT MATCHED SKY. The single comparable number: nMAD in the emptiest
   decile of each frame, plus the sim's value interpolated to the REAL frame's
   sky so the photon term is not charged against the simulator twice.

C. THE CORRELATION CONTROL, which is the one that can change the prescription.
   The real frames are drizzled mosaics, so their noise is spatially
   CORRELATED; the simulator adds independent per-pixel noise. Pixel sigma
   therefore understates real noise in exactly the statistic that matters for
   detection. We measure noise through a PSF-matched filter -- the same
   weighting `dchi2` uses in the scorer -- and report

       corr = sigma(resid * psf) / (sigma_pix * sqrt(sum psf^2))

   which is 1.0 for white noise and > 1 for positively correlated noise. If the
   real frame reads > 1 and the sim reads 1.0, then matching sigma_pix does NOT
   match detection noise, and a scalar --noise-aug cannot close the gap.

Usage:
    python sim_real_noise_gap.py
    python sim_real_noise_gap.py --block 32 --out-dir noise_gap_out
"""
import argparse
import json
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.signal import fftconvolve

ML = Path("/home/alex/noir_ml/global/ml-decon")
MY = Path("/home/alex/noir_ml/mycode")

FRAMES = {
    "f435w": dict(
        sim=ML / "data/m32_sim/sim_f435w_conv.fits",
        real=ML / "data/m32_l160/m32b_phase_v2ef.fits",
        psf=MY / "psf_m32_v2_centred.fits",
    ),
    "f555w": dict(
        sim=ML / "data/m32_sim/sim_f555w_conv.fits",
        real=ML / "data/m32_l640/m32v_phase_v2ef.fits",
        psf=MY / "psf_m32v_v2_centred.fits",
    ),
}
NMAD = 1.4826


def load(path):
    with fits.open(path) as hd:
        for h in hd:
            if h.data is not None and h.data.ndim == 2:
                return np.asarray(h.data, dtype=np.float64)
    raise SystemExit(f"no 2-D image in {path}")


def block_background(img, block):
    """Local background by block median, bilinear-upsampled back to full size.

    A block median rather than a running median_filter: 150x faster on 2048^2
    and the difference is irrelevant at block >> PSF. It tracks sky PLUS the
    unresolved confusion floor, which is what we want -- confusion is signal,
    and charging it to the noise is the error this script exists to avoid.
    """
    n = img.shape[0] // block
    tiles = img[:n * block, :n * block].reshape(n, block, n, block)
    coarse = np.median(tiles.transpose(0, 2, 1, 3).reshape(n, n, -1), axis=2)
    # bilinear upsample onto pixel centres of the original grid
    yi = (np.arange(img.shape[0]) + 0.5) / block - 0.5
    xi = (np.arange(img.shape[1]) + 0.5) / block - 0.5
    yi = np.clip(yi, 0, n - 1)
    xi = np.clip(xi, 0, n - 1)
    y0 = np.floor(yi).astype(int); y1 = np.minimum(y0 + 1, n - 1)
    x0 = np.floor(xi).astype(int); x1 = np.minimum(x0 + 1, n - 1)
    wy = (yi - y0)[:, None]; wx = (xi - x0)[None, :]
    top = coarse[np.ix_(y0, x0)] * (1 - wx) + coarse[np.ix_(y0, x1)] * wx
    bot = coarse[np.ix_(y1, x0)] * (1 - wx) + coarse[np.ix_(y1, x1)] * wx
    return top * (1 - wy) + bot * wy


def nmad(v):
    v = v[np.isfinite(v)]
    return float(NMAD * np.median(np.abs(v - np.median(v)))) if len(v) else np.nan


def ptc(bkg, resid, nbin=10):
    """nMAD of the residual in bins of local background level."""
    q = np.quantile(bkg, np.linspace(0, 1, nbin + 1))
    out = []
    for lo, hi in zip(q[:-1], q[1:]):
        m = (bkg >= lo) & (bkg < hi)
        if m.sum() < 5000:
            continue
        out.append((float(np.median(bkg[m])), nmad(resid[m]), int(m.sum())))
    return out


def source_mask(resid, nsig=2.0, grow=2, iters=3):
    """Boolean 'this pixel is sky' mask: iterative clip, then dilate.

    Without this every noise number below is a SOURCE number -- the first
    version of this script reported a correlation factor of 3-6 for the
    simulator, whose noise is independent per pixel by construction. That was
    faint stars being concentrated by the matched filter, not correlated noise.
    """
    from scipy.ndimage import binary_dilation
    m = np.ones(resid.shape, dtype=bool)
    for _ in range(iters):
        s = nmad(resid[m])
        med = np.median(resid[m])
        m = np.abs(resid - med) < nsig * s
    if grow:
        m = ~binary_dilation(~m, iterations=grow)
    return m


def masked_acf(resid, mask, half=6):
    """2-D noise autocorrelation on masked data, normalised to ACF(0)=1.

    Standard masked estimator: correlate the zero-filled residual and divide
    by the correlation of the mask, so each lag is normalised by its own
    number of VALID pairs rather than by the frame size.
    """
    r = np.where(mask, resid - np.median(resid[mask]), 0.0)
    m = mask.astype(np.float64)
    R = np.fft.rfft2(r)
    M = np.fft.rfft2(m)
    num = np.fft.irfft2(R * np.conj(R), s=resid.shape)
    den = np.fft.irfft2(M * np.conj(M), s=resid.shape)
    n = 2 * half + 1
    acf = np.empty((n, n))
    for i, dy in enumerate(range(-half, half + 1)):
        for j, dx in enumerate(range(-half, half + 1)):
            d = den[dy, dx]
            acf[i, j] = num[dy, dx] / d if d > 100 else np.nan
    return acf / acf[half, half]


def detection_penalty(acf, psf):
    """How much more noise a PSF-matched filter sees than the white-noise case.

    Var(sum w_i n_i) = sigma^2 * sum_d PACF(d) * rho(d), where PACF is the
    PSF's own autocorrelation. White noise (rho = delta) gives sigma^2*sum w^2.
    So the penalty is sqrt(sum_d PACF(d) rho(d) / PACF(0)). This is exactly
    the factor by which a dchi2 threshold is mis-set if the training noise is
    white and the real noise is not.
    """
    half = acf.shape[0] // 2
    pa = fftconvolve(psf, psf[::-1, ::-1], mode="full")
    c = pa.shape[0] // 2
    pac = pa[c - half:c + half + 1, c - half:c + half + 1]
    good = np.isfinite(acf)
    num = float((pac[good] * acf[good]).sum())
    return float(np.sqrt(max(num, 0.0) / pa[c, c]))


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--block", type=int, default=32,
                   help="background block size (px); must be >> PSF")
    p.add_argument("--nbin", type=int, default=10)
    p.add_argument("--empty-frac", type=float, default=0.10)
    p.add_argument("--out-dir", type=Path, default=Path("noise_gap_out"))
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    for band, cfg in FRAMES.items():
        psf = np.asarray(fits.getdata(cfg["psf"]), dtype=np.float64).squeeze()
        psf = np.clip(psf, 0, None)
        psf /= psf.sum()

        print("=" * 78)
        print(f"BAND {band.upper()}   psf {cfg['psf'].name}  "
              f"sum(psf^2) {(psf ** 2).sum():.5f}")
        print("=" * 78)

        rec = {}
        for which in ("sim", "real"):
            img = load(cfg[which])
            bkg = block_background(img, a.block)
            resid = img - bkg
            sky = source_mask(resid)

            # every number below is measured on SKY PIXELS ONLY
            curve = ptc(bkg[sky], resid[sky], a.nbin)
            acf = masked_acf(resid, sky)
            pen = detection_penalty(acf, psf)
            s_pix = nmad(resid[sky])
            h = acf.shape[0] // 2

            rec[which] = dict(
                path=str(cfg[which]),
                sky_median=float(np.median(img)),
                sky_pixel_frac=float(sky.mean()),
                ptc=[dict(bkg=b, sigma=s, n=n) for b, s, n in curve],
                sigma_pix=s_pix,
                acf_lag1=[float(acf[h, h + 1]), float(acf[h + 1, h])],
                acf_lag2=[float(acf[h, h + 2]), float(acf[h + 2, h])],
                acf_lag3=[float(acf[h, h + 3]), float(acf[h + 3, h])],
                detection_penalty=pen,
            )
            print(f"\n[{which}] {Path(cfg[which]).name}  "
                  f"sky median {np.median(img):.1f} e-   "
                  f"sky pixels {100 * sky.mean():.1f}%")
            print(f"  {'local bkg':>11}{'nMAD':>9}{'Var':>11}{'Npix':>10}")
            for b, s, n in curve:
                print(f"  {b:11.1f}{s:9.2f}{s ** 2:11.1f}{n:10d}")
            print(f"  sigma_pix (sky only) {s_pix:.2f}")
            print(f"  noise ACF  lag1 {acf[h, h + 1]:+.4f} / "
                  f"{acf[h + 1, h]:+.4f}   lag2 {acf[h, h + 2]:+.4f} / "
                  f"{acf[h + 2, h]:+.4f}   lag3 {acf[h, h + 3]:+.4f} / "
                  f"{acf[h + 3, h]:+.4f}")
            print(f"  detection penalty {pen:.3f}   (1.000 = white noise)")

        # --- the comparison, at MATCHED sky ---------------------------------
        sim_c = np.array([[d["bkg"], d["sigma"]] for d in rec["sim"]["ptc"]])
        real_c = np.array([[d["bkg"], d["sigma"]] for d in rec["real"]["ptc"]])

        # Compare on the sky range the two frames SHARE. Outside the overlap
        # np.interp silently clamps to an endpoint, which is how the first
        # version reported a 'matched-sky' ratio identical to the raw one.
        lo = max(sim_c[0, 0], real_c[0, 0])
        hi = min(sim_c[-1, 0], real_c[-1, 0])
        if hi <= lo:
            raise SystemExit(f"[{band}] sky ranges do not overlap: "
                             f"sim {sim_c[0, 0]:.0f}-{sim_c[-1, 0]:.0f} "
                             f"real {real_c[0, 0]:.0f}-{real_c[-1, 0]:.0f}")
        grid = np.linspace(lo, hi, 25)
        s_sim = np.interp(grid, sim_c[:, 0], sim_c[:, 1])
        s_real = np.interp(grid, real_c[:, 0], real_c[:, 1])
        matched = float(np.median(s_real / s_sim))

        raw = rec["real"]["sigma_pix"] / rec["sim"]["sigma_pix"]
        det = matched * (rec["real"]["detection_penalty"]
                         / rec["sim"]["detection_penalty"])

        # Var = mu/g + read^2 over the shared range. With sources masked the
        # line is interpretable; characterize_sim.py's whole-range fit was
        # confusion-dominated and returned slopes of 65 and 141.
        fit = {}
        for which, c in (("sim", sim_c), ("real", real_c)):
            m = (c[:, 0] >= lo) & (c[:, 0] <= hi)
            mu, var = c[m, 0], c[m, 1] ** 2
            if len(mu) < 3:
                fit[which] = dict(inv_gain=float("nan"), read_sigma=float("nan"))
                continue
            A = np.vstack([mu, np.ones_like(mu)]).T
            slope, inter = np.linalg.lstsq(A, var, rcond=None)[0]
            fit[which] = dict(
                inv_gain=float(slope), read_var=float(inter),
                read_sigma=float(np.sqrt(inter)) if inter > 0 else float("nan"))

        print(f"\n--- {band.upper()} GAP " + "-" * 56)
        print(f"  overlap sky range {lo:.0f}-{hi:.0f} e-")
        print(f"  sigma_pix          sim {rec['sim']['sigma_pix']:7.2f}   "
              f"real {rec['real']['sigma_pix']:7.2f}   real/sim {raw:.3f}")
        print(f"  AT MATCHED SKY     real/sim {matched:.3f}   "
              f"<- what a noise recalibration must close")
        print(f"  detection penalty  sim {rec['sim']['detection_penalty']:.3f}"
              f"   real {rec['real']['detection_penalty']:.3f}")
        print(f"  EFFECTIVE for detection  real/sim {det:.3f}   "
              f"<- including the correlation term")
        print(f"  noise law    sim  1/g {fit['sim']['inv_gain']:7.3f}  "
              f"read {fit['sim']['read_sigma']:7.2f} e-")
        print(f"               real 1/g {fit['real']['inv_gain']:7.3f}  "
              f"read {fit['real']['read_sigma']:7.2f} e-")

        rec["gap"] = dict(ratio_raw=raw, ratio_matched_sky=matched,
                          ratio_effective_detection=det,
                          overlap_sky=[float(lo), float(hi)], noise_law=fit)
        summary[band] = rec
        print()

    out = a.out_dir / "sim_real_noise_gap.json"
    out.write_text(json.dumps(summary, indent=2))

    print("=" * 78)
    print("SUMMARY -- the number a --noise-aug / recalibration should target")
    print("=" * 78)
    print(f"  {'band':>6}{'raw':>9}{'matched sky':>14}{'effective':>12}"
          f"{'pen sim':>10}{'pen real':>10}")
    for b, r in summary.items():
        g = r["gap"]
        print(f"  {b:>6}{g['ratio_raw']:9.3f}{g['ratio_matched_sky']:14.3f}"
              f"{g['ratio_effective_detection']:12.3f}"
              f"{r['sim']['detection_penalty']:10.3f}"
              f"{r['real']['detection_penalty']:10.3f}")
    print(f"\n[out] {out}")


if __name__ == "__main__":
    main()
