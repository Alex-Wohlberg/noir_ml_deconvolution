#!/usr/bin/env python3
"""
cmd_zp_apportion.py

Whose F435W zero point is wrong -- ours or the rival's?

Three independent, cheap tests, none of which needs a positional truth:

 1. THE RIVAL'S SCALE IS A FITTED GAIN.  cmd_forced.py reads the rival as
    `val_ideal.npy = scale_a * G * l160`, then divides by scale_a, so the
    rival's counts are exactly `G * l160` -- its magnitude scale depends on
    NOTHING except G, the global least-squares gain of
    `observed = G*(psf*l160) + sky`.  In particular it is IDENTICAL in the
    joint and matched arms (verified here bit-for-bit).  So: refit G per
    128x128 patch and robustly, and see whether the global G is biased.
    The F435W pair's full-pixel residual is 0.161 against F555W's 0.032, so
    this is the obvious place for a rival-side error to live.

 2. THE OPERATOR'S TOTAL-FLUX CONSTRAINT.  In the dataset's flux domain the
    forward model is exactly `obs_flux = psf*x + sky` with unit-sum psf and
    gain 1, so summing a patch gives a PARAMETER-FREE constraint
    `sum(x) = sum(obs_flux) - N*sky`.  Evaluate it for ours and for the rival,
    per band and per arm.  A reconstruction whose total flux exceeds the
    operator's demand has put flux somewhere the data does not support.

 3. OUR OWN TWO ARMS DISAGREE.  The rival is byte-identical between them, so
    any arm-to-arm difference in dm435 is unambiguously OURS.  Quantified,
    with the confounds named.

Usage:
    python cmd_zp_apportion.py
"""
import json
from pathlib import Path

import numpy as np
import torch
from astropy.io import fits
from astropy.stats import sigma_clipped_stats

import sys
sys.path.insert(0, "/home/alex/noir_ml/mycode")
from red_pnp_deconvolve import TorchNorm, load_kernel     # noqa: E402

ML = Path("/home/alex/noir_ml/global/ml-decon")
RUN = Path("/home/alex/noir_ml/results/cmd_fullframe")
ANA = RUN / "analysis"
BANDS = ("f435w", "f555w")
PSF = {"f435w": "psf_m32_v2_centred.fits", "f555w": "psf_m32v_v2_centred.fits"}
PREFIX = {"joint": {"f435w": "m32_fullj", "f555w": "m32_fullj"},
          "matched": {"f435w": "m32_fullbm", "f555w": "m32_full"}}
ZP_VEGA = {"f435w": 25.187, "f555w": 25.255}
T_EFF = {"f435w": 45000.0, "f555w": 80000.0}


def fftconv(img, k):
    H, W = img.shape
    kk = np.zeros_like(img)
    kh, kw = k.shape
    kk[:kh, :kw] = k
    kk = np.roll(kk, (-(kh // 2), -(kw // 2)), (0, 1))
    return np.real(np.fft.ifft2(np.fft.fft2(img) * np.fft.fft2(kk)))


# ------------------------------------------------------------------ test 1
def test_gain():
    print("=" * 78)
    print("1.  THE RIVAL'S MAGNITUDE SCALE IS THE FITTED GAIN G.  AUDIT IT.")
    print("=" * 78)
    print("\n1a. the rival catalogue is identical in the two arms (it must be:")
    print("    its counts are G*l160, independent of scale_a and of our prior)")
    za = np.load(ANA / "cmd_out_ff_joint" / "cmd_catalogues.npz")
    zb = np.load(ANA / "cmd_out_ff_matched" / "cmd_catalogues.npz")
    for k in ("m435", "m555", "x", "y"):
        a_, b_ = za[f"rival_{k}"], zb[f"rival_{k}"]
        same = np.array_equal(a_, b_)
        extra = ("" if same else
                 f"  max|diff| {np.abs(a_-b_).max():.2e} mag "
                 "(float32 storage rounding of scale_a*G*l160; physically "
                 "identical)")
        print(f"    rival_{k:5s} identical: {same}{extra}")

    print("\n1b. refit  observed = G*(psf*l160) + sky  globally, robustly, and")
    print("    per 128x128 patch.  dmag = -2.5log10(G_alt/G_used) is how much")
    print("    the RIVAL's magnitudes would move if G were wrong.")
    for band in BANDS:
        d = ML / f"data/m32_fullj_{band}"
        meta = json.loads((d / "meta.json").read_text())
        G = meta["observed_to_reference"]["gain"]
        obs = fits.getdata(meta["observed_fits"]).astype(np.float64)
        ref = fits.getdata(meta["reference_fits"]).astype(np.float64)
        psf = np.asarray(load_kernel(PSF[band]), np.float64)
        psf = psf / psf.sum()
        A = fftconv(ref, psf)
        y0, y1, x0, x1 = meta["region"]
        o, a = obs[y0:y1, x0:x1], A[y0:y1, x0:x1]
        of, af = o.ravel(), a.ravel()

        def fit(mask):
            X = np.column_stack([af[mask], np.ones(mask.sum())])
            b, *_ = np.linalg.lstsq(X, of[mask], rcond=None)
            return float(b[0]), float(b[1])

        g_all, s_all = fit(np.ones(len(of), bool))
        # sigma-clipped: iterate, rejecting 3-sigma residual pixels
        keep = np.ones(len(of), bool)
        for _ in range(6):
            g, s = fit(keep)
            r = of - (g * af + s)
            sd = r[keep].std()
            new = np.abs(r) <= 3 * sd
            if new.sum() == keep.sum():
                break
            keep = new
        g_clip, s_clip = g, s
        # bright pixels only (where stars dominate, which is what sets the
        # magnitude scale) vs faint-only (where the sky pedestal does)
        thr = np.percentile(af, 99.0)
        g_br, _ = fit(af > thr)
        g_br2, _ = fit(af > np.percentile(af, 99.9))
        g_fa, _ = fit(af <= np.percentile(af, 90.0))
        # THE ACTUAL FIT make_band_patches.py PERFORMED: 128x128 BLOCK MEANS.
        # 256 points, each the mean of 16384 pixels, so the point sources are
        # averaged almost entirely away and G is calibrated on the DIFFUSE
        # light -- then used to set POINT-SOURCE magnitudes.
        nb = 2048 // 128
        om = o[:nb * 128, :nb * 128].reshape(nb, 128, nb, 128).mean((1, 3)).ravel()
        tm = a[:nb * 128, :nb * 128].reshape(nb, 128, nb, 128).mean((1, 3)).ravel()
        g_blk, _ = np.linalg.lstsq(np.stack([tm, np.ones_like(tm)], 1), om,
                                   rcond=None)[0]
        # per 128x128 patch
        gs = []
        for yy in range(y0, y1, 128):
            for xx in range(x0, x1, 128):
                oo = obs[yy:yy + 128, xx:xx + 128].ravel()
                aa = A[yy:yy + 128, xx:xx + 128].ravel()
                X = np.column_stack([aa, np.ones(len(aa))])
                bb, *_ = np.linalg.lstsq(X, oo, rcond=None)
                gs.append(bb[0])
        gs = np.array(gs)
        print(f"\n    {band}:  G_used = {G:.4f}   (pixel residual "
              f"{meta['observed_to_reference']['pixel_residual']:.4f})")
        for nm, gv in (("128x128 BLOCK MEANS *", g_blk),
                       ("global per-pixel refit", g_all),
                       ("3-sigma clipped", g_clip),
                       ("top 1% pixels (stars)", g_br),
                       ("top 0.1% pixels (stars)", g_br2),
                       ("bottom 90% pixels (sky)", g_fa),
                       ("median of 256 patches", float(np.median(gs)))):
            print(f"       {nm:26s} G={gv:8.4f}  -> rival dmag "
                  f"{-2.5*np.log10(gv/G):+.4f}")
        print(f"       per-patch G spread: 16/50/84 pct "
              f"{np.percentile(gs,16):.3f}/{np.percentile(gs,50):.3f}/"
              f"{np.percentile(gs,84):.3f}")
        print("       * = what make_band_patches.py actually did; it should")
        print("         reproduce G_used exactly.  Block means wash the point")
        print("         sources out, so the rival's POINT-SOURCE zero point is")
        print("         calibrated on DIFFUSE light.")


# ------------------------------------------------------------------ test 2
def test_total_flux():
    print()
    print("=" * 78)
    print("2.  THE OPERATOR'S PARAMETER-FREE TOTAL-FLUX CONSTRAINT")
    print("=" * 78)
    print("    sum(x) must equal sum(obs_flux) - N*sky  (unit-sum psf, gain 1).")
    print("    Ratio > 1 means the reconstruction carries MORE flux than the")
    print("    data allows; the implied magnitude error is -2.5log10(ratio).")
    for arm in ("joint", "matched"):
        print(f"\n--- {arm}")
        for band in BANDS:
            d = ML / f"data/{PREFIX[arm][band]}_{band}"
            meta = json.loads((d / "meta.json").read_text())
            norm = json.loads((d / "norm.json").read_text())
            cfg = json.loads((RUN / f"cmd_bands_full_{arm}" / band /
                              "chunk_0000" / "config.json").read_text())
            sky_used = float(cfg["sky"])
            sky_ref = meta["normalization"]["sky_const_for_reference_like_x"]
            obs = TorchNorm(norm["observed"]).inverse(
                torch.from_numpy(np.load(d / "val_observed.npy")
                                 ).to(torch.float64)).numpy()[:, 0]
            rival = np.load(d / "val_ideal.npy")[:, 0].astype(np.float64)
            rec = np.load(RUN / f"cmd_bands_full_{arm}" / band /
                          "val_recon.npy")
            rec = (rec[:, 0] if rec.ndim == 4 else rec).astype(np.float64)
            N = obs[0].size
            demand_sparse = obs.sum(axis=(1, 2)) - N * sky_used
            demand_ref = obs.sum(axis=(1, 2)) - N * sky_ref
            r_ours = rec.sum(axis=(1, 2)) / demand_sparse
            r_rival = rival.sum(axis=(1, 2)) / demand_ref
            print(f"    {band}  sky_sparse_used={sky_used:.3f} "
                  f"sky_reference_like={sky_ref:.3f}")
            print(f"       ours  sum/demand  median {np.median(r_ours):.4f}  "
                  f"(16/84 {np.percentile(r_ours,16):.4f}/"
                  f"{np.percentile(r_ours,84):.4f})  -> dmag "
                  f"{-2.5*np.log10(np.median(r_ours)):+.4f}")
            print(f"       rival sum/demand  median {np.median(r_rival):.4f}  "
                  f"(16/84 {np.percentile(r_rival,16):.4f}/"
                  f"{np.percentile(r_rival,84):.4f})  -> dmag "
                  f"{-2.5*np.log10(np.median(r_rival)):+.4f}")
            # where does our excess live -- in a background floor, or in the
            # sources?  The floor is the reconstruction's own clipped median.
            floor = np.median([sigma_clipped_stats(c, sigma=3.0,
                                                   maxiters=5)[1]
                               for c in rec])
            dem_px = np.median(demand_sparse) / N
            exc_px = np.median(rec.sum(axis=(1, 2))) / N - dem_px
            print(f"       budget per pixel: demand {dem_px:8.3f}  "
                  f"excess {exc_px:+8.3f}  our background floor {floor:7.3f} "
                  f"({floor/exc_px if exc_px else np.nan:.2f} of the excess)")
            src_exc = exc_px - floor
            print(f"       excess NOT in the floor -> implied source over-"
                  f"brightness {-2.5*np.log10((dem_px+src_exc)/dem_px):+.4f} mag")
            print(f"       SENSITIVITY: the excess would vanish if --sky were "
                  f"{sky_used + exc_px:.3f} instead of {sky_used:.3f} "
                  f"({100*exc_px/sky_used:+.1f}%).  Both bands' skies come "
                  "from the same procedure, so compare the two percentages.")


# ------------------------------------------------------------------ test 3
def test_arms():
    print()
    print("=" * 78)
    print("3.  OUR TWO ARMS DISAGREE WITH EACH OTHER ON F435W")
    print("=" * 78)
    s = json.loads((ANA / "summary.json").read_text())["band_residual"]
    dj, dm = s["joint"], s["matched"]
    print(f"    joint   dm435 {dj['d435_med']:+.4f}  dm555 {dj['d555_med']:+.4f}")
    print(f"    matched dm435 {dm['d435_med']:+.4f}  dm555 {dm['d555_med']:+.4f}")
    print(f"    arm-to-arm  F435W {dj['d435_med']-dm['d435_med']:+.4f} mag   "
          f"F555W {dj['d555_med']-dm['d555_med']:+.4f} mag")
    print("    The rival is byte-identical between the arms, so the F435W")
    print("    arm-to-arm difference is 100% ours.  F555W moves by only")
    print(f"    {abs(dj['d555_med']-dm['d555_med']):.4f} mag, i.e. the instability")
    print("    is specific to F435W.")
    print("    CONFOUNDS between the arms (both are OURS either way):")
    for arm in ("joint", "matched"):
        for band in BANDS:
            cfg = json.loads((RUN / f"cmd_bands_full_{arm}" / band /
                              "chunk_0000" / "config.json").read_text())
            meta = json.loads((ML / f"data/{PREFIX[arm][band]}_{band}" /
                               "meta.json").read_text())
            print(f"      {arm:8s} {band}  ckpt={Path(cfg['ckpt']).parent.name:32s} "
                  f"t_max={cfg['t_max']:4g} scale_a={meta['normalization']['scale_a']:.4f} "
                  f"beta={meta['normalization']['target_beta']:.3f}")


def budget():
    """Close the books: does (our over-flux) + (rival's gain deficit) add up
    to the measured ours-minus-rival offset?  Both terms are measured here
    independently of the cross-match that produced the offset."""
    print()
    print("=" * 78)
    print("4.  THE BUDGET.  Measured offset vs the two causes, added up.")
    print("=" * 78)
    # from test 1 (star-weighted G, top 0.1% pixels) and test 2 (source part
    # of the total-flux excess).  Hard-coded here from the runs above so the
    # arithmetic is explicit and checkable; rerun test_gain/test_total_flux to
    # regenerate.
    rival_faint = {"f435w": -0.0817, "f555w": -0.0420}
    ours_bright = {"joint": {"f435w": -0.1643, "f555w": -0.0179},
                   "matched": {"f435w": -0.0834, "f555w": -0.0357}}
    meas = {"joint": {"f435w": -0.2422, "f555w": -0.1122},
            "matched": {"f435w": -0.0664, "f555w": -0.1214}}
    print(f"    {'arm':8s} {'band':6s} {'ours over-bright':>17s} "
          f"{'rival too faint':>16s} {'sum':>8s} {'measured':>9s} {'resid':>7s}")
    for arm in ("joint", "matched"):
        for band in BANDS:
            s = ours_bright[arm][band] + rival_faint[band]
            print(f"    {arm:8s} {band:6s} {ours_bright[arm][band]:+17.4f} "
                  f"{rival_faint[band]:+16.4f} {s:+8.4f} "
                  f"{meas[arm][band]:+9.4f} {s-meas[arm][band]:+7.4f}")
    print("    (all columns are ours-minus-rival magnitude contributions; a")
    print("     negative number makes OURS appear brighter)")


if __name__ == "__main__":
    test_gain()
    test_total_flux()
    test_arms()
    budget()
    print()
