#!/usr/bin/env python3
"""Is the real m32 PSF spatially variable ENOUGH to be learnable?

WHY THIS EXISTS
---------------
`train_psf_conditional_diffusion.py` can already condition the prior on the
beam (input channel + pooled embedding + `--psf-cross-attn`). The open question
is not whether we CAN condition on a locally varying PSF, but whether the real
frame's variation is above the floor where a network can see it at all.

`gen_psf_bank_data.py` established that floor by jittering a known PSF and
measuring how far the observation moved, in units of the noise:

    size x1.01 -> 0.12    x1.05 -> 0.50    x1.20 -> 1.73
    size x1.02 -> 0.21    x1.10 -> 0.95    x1.40 -> 2.90

A +-2% jitter moves the data by a fifth of the noise -- no gradient, and the
network correctly learns to ignore the PSF channel. The working threshold from
that study is ~x1.4 before the beam is a usable cue.

So this script measures the SAME quantity on the real frame:

    1. Split the observed frame into a grid of cells.
    2. Build an ePSF per cell from bright, isolated, unsaturated stars.
    3. Re-blur a realistic star field with each cell's PSF and with the pooled
       global PSF, and report RMS(difference) / sigma_background.
    4. Calibrate that number against a ladder of synthetic size-jitters of the
       global PSF, so the answer lands in the units the x1.4 threshold is
       stated in -- "the measured spatial variation is equivalent to a xN.NN
       size jitter".

Step 4 is the point. An FWHM spread in pixels is not decidable against the
threshold; an equivalent-jitter factor is.

THE STAND-IN STAR FIELD. Re-blurring needs the underlying field `x`, which on a
real frame is exactly what we do not have. We use the RIVAL DECONVOLUTION
(l160/l640) rescaled into the observed frame's flux units by the gain fitted in
the dataset's meta.json. That is NOT a truth, and it does not need to be: this
step only needs a sparse stellar field with realistic positions and amplitudes
in the right units. Any reasonable stand-in gives the same ratio, because the
metric is a DIFFERENCE of two convolutions of the same field.

Usage
-----
    python psf_spatial_variation.py --band f435w --grid 4
    python psf_spatial_variation.py --band f555w --grid 4 --isolation 16
"""
import argparse
import json
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.nddata import NDData
from astropy.stats import sigma_clipped_stats
from photutils.psf import EPSFBuilder, extract_stars
from scipy.ndimage import map_coordinates
from scipy.signal import fftconvolve

from estimate_epsf_blind import find_isolated_stars, load_image

ML = Path("/home/alex/noir_ml/global/ml-decon")

# The exact frames the full-frame two-band CMD consumed (from each dataset's
# meta.json: observed_fits / reference_fits / psf / observed_to_reference.gain).
BANDS = {
    "f435w": dict(
        observed=ML / "data/m32_l160/m32b_phase_v2ef.fits",
        rival=ML / "data/m32/m32b_phase_v2l160.fits",
        psf=Path("/home/alex/noir_ml/mycode/psf_m32_v2_centred.fits"),
        gain=17.80736365620376,
    ),
    "f555w": dict(
        observed=ML / "data/m32_l640/m32v_phase_v2ef.fits",
        rival=ML / "data/m32_l640/m32v_phase_v2l640.fits",
        psf=Path("/home/alex/noir_ml/mycode/psf_m32v_v2_centred.fits"),
        gain=17.73670840365509,
    ),
}


def build_epsf(img, median, tbl, size, maxiters):
    """Stack cutouts into a native-sampling, unit-sum kernel."""
    stars = extract_stars(NDData(data=img - median), tbl, size=size)
    builder = EPSFBuilder(oversampling=1, maxiters=maxiters, progress_bar=False)
    epsf, _ = builder(stars)
    k = np.clip(np.asarray(epsf.data, dtype=np.float64), 0, None)
    return k / k.sum(), len(stars)


def moments(k):
    """Second-moment width per axis and elongation, on the unit-sum kernel.

    NOTE this is a MOMENT width, not a half-max FWHM, and for a kernel with
    broad wings it is several times larger -- the production psf_m32_v2 reads
    7.85 px here against the frame's quoted half-max FWHM of 3.10. It is used
    because moments are differentiable in the wings, which is where PSF
    variation actually lives. `fwhm_halfmax` below is the comparable-to-the-
    literature number. Never table the two together.
    """
    n = k.shape[0]
    c = n // 2
    g = np.arange(n) - c
    yy, xx = np.meshgrid(g, g, indexing="ij")
    w = k / k.sum()
    mx = (w * xx).sum()
    my = (w * yy).sum()
    sx = np.sqrt((w * (xx - mx) ** 2).sum())
    sy = np.sqrt((w * (yy - my) ** 2).sum())
    f = 2.0 * np.sqrt(2.0 * np.log(2.0))
    return f * sx, f * sy, max(sx, sy) / max(min(sx, sy), 1e-12)


def fwhm_halfmax(k):
    """Half-max FWHM from the azimuthally averaged profile, in pixels."""
    n = k.shape[0]
    c = n // 2
    g = np.arange(n) - c
    yy, xx = np.meshgrid(g, g, indexing="ij")
    r = np.sqrt(xx ** 2 + yy ** 2).ravel()
    v = k.ravel()
    edges = np.arange(0, c + 1, 0.5)
    prof, rad = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (r >= lo) & (r < hi)
        if m.sum():
            prof.append(v[m].mean())
            rad.append(0.5 * (lo + hi))
    prof, rad = np.array(prof), np.array(rad)
    half = prof[0] / 2.0
    below = np.where(prof < half)[0]
    if not len(below):
        return float("nan")
    i = below[0]
    if i == 0:
        return float(2 * rad[0])
    # linear interpolation onto the half-max crossing
    f = (prof[i - 1] - half) / max(prof[i - 1] - prof[i], 1e-12)
    return float(2 * (rad[i - 1] + f * (rad[i] - rad[i - 1])))


def scale_psf(k, factor):
    """Resample the kernel by `factor` about its centre, renormalised.

    factor > 1 = a WIDER beam. Used only to build the calibration ladder, so it
    has to match gen_psf_bank_data.py's 'size xN' convention.
    """
    n = k.shape[0]
    c = (n - 1) / 2.0
    g = np.arange(n) - c
    yy, xx = np.meshgrid(g, g, indexing="ij")
    coords = np.array([yy / factor + c, xx / factor + c])
    out = map_coordinates(k, coords, order=3, mode="constant", cval=0.0)
    out = np.clip(out, 0, None)
    return out / out.sum()


def reblur_delta(field, ka, kb, sigma):
    """RMS(field*ka - field*kb) / sigma -- the learnability metric.

    One convolution with the DIFFERENCE kernel, not two convolutions
    subtracted: the difference of two unit-sum kernels sums to zero, so the
    sky pedestal cancels exactly and no background term is needed.
    """
    d = fftconvolve(field, ka - kb, mode="same")
    return float(np.sqrt((d ** 2).mean()) / sigma)


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--band", choices=sorted(BANDS), default="f435w")
    p.add_argument("--grid", type=int, default=4, help="grid is N x N cells")
    p.add_argument("--size", type=int, default=31, help="kernel size (odd)")
    p.add_argument("--fwhm", type=float, default=3.1,
                   help="DAOStarFinder matched filter; m32 ef is ~3.10 px")
    p.add_argument("--nsigma", type=float, default=10.0)
    p.add_argument("--isolation", type=float, default=16.0)
    p.add_argument("--sat-frac", type=float, default=0.02)
    p.add_argument("--maxiters", type=int, default=8)
    p.add_argument("--out-dir", type=Path, default=Path("psf_spatial_out"))
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)

    cfg = BANDS[a.band]
    img = load_image(cfg["observed"])
    _, median, sigma = sigma_clipped_stats(img, sigma=3.0, maxiters=5)
    print(f"[in]   {cfg['observed'].name}  {img.shape}")
    print(f"[bkg]  median {median:.2f}  sigma {sigma:.2f}")

    # The stand-in field, in the OBSERVED frame's flux units. See the module
    # docstring: a difference-of-convolutions, so this need not be a truth.
    field = load_image(cfg["rival"]) * cfg["gain"]
    print(f"[field] {cfg['rival'].name} x gain {cfg['gain']:.3f}  "
          f"-> std {field.std():.1f}")

    rng = np.random.default_rng(0)
    n = img.shape[0] // a.grid
    cells, pooled = [], []
    for iy in range(a.grid):
        for ix in range(a.grid):
            sub = img[iy * n:(iy + 1) * n, ix * n:(ix + 1) * n]
            try:
                tbl, sub_med = find_isolated_stars(
                    sub, a.fwhm, a.nsigma, a.isolation, a.sat_frac,
                    edge=a.size, verbose=False)
                k, nstar = build_epsf(sub, sub_med, tbl, a.size, a.maxiters)
            except Exception as e:                     # noqa: BLE001
                print(f"[cell {iy},{ix}] FAILED: {type(e).__name__}: {e}")
                continue
            fx, fy, elong = moments(k)

            # SPLIT-HALF CONTROL -- the whole measurement turns on this.
            # With ~30 stars a cell's ePSF carries real estimation noise, and
            # noise alone makes cells differ. Build two ePSFs from disjoint
            # random halves of the SAME cell: any difference between them is
            # pure noise, since they share a position on the frame.
            half = float("nan")
            if nstar >= 12:
                idx = rng.permutation(len(tbl))
                h = len(idx) // 2
                try:
                    ka, _ = build_epsf(sub, sub_med, tbl[idx[:h]],
                                       a.size, a.maxiters)
                    kb, _ = build_epsf(sub, sub_med, tbl[idx[h:2 * h]],
                                       a.size, a.maxiters)
                    half = reblur_delta(field, ka, kb, sigma)
                except Exception as e:                 # noqa: BLE001
                    print(f"[cell {iy},{ix}] split-half failed: "
                          f"{type(e).__name__}: {e}")

            cells.append(dict(iy=iy, ix=ix, nstar=nstar, k=k, split_half=half,
                              fwhm_x=fx, fwhm_y=fy, elong=elong))
            # pooled stars for the global reference, in FRAME coordinates
            t = tbl.copy()
            t["x"] += ix * n
            t["y"] += iy * n
            pooled.append(t)
            print(f"[cell {iy},{ix}] {nstar:3d} stars  "
                  f"FWHM {fx:.2f} x {fy:.2f}  elong {elong:.3f}")

    if len(cells) < 2:
        raise SystemExit("fewer than 2 cells succeeded -- relax --isolation")

    from astropy.table import vstack
    glob_tbl = vstack(pooled)
    k_glob, n_glob = build_epsf(img, median, glob_tbl, a.size, a.maxiters)
    gx, gy, ge = moments(k_glob)
    print(f"\n[global] {n_glob} stars  FWHM {gx:.2f} x {gy:.2f}  elong {ge:.3f}")

    k_prod = np.asarray(fits.getdata(cfg["psf"]), dtype=np.float64).squeeze()
    k_prod = np.clip(k_prod, 0, None)
    k_prod /= k_prod.sum()
    px, py, pe = moments(k_prod)
    print(f"[prod]   {cfg['psf'].name}  FWHM {px:.2f} x {py:.2f}  "
          f"elong {pe:.3f}   <- the PSF the solver actually uses")

    # ---- calibration ladder, in gen_psf_bank_data.py's own units ------------
    ladder = [1.01, 1.02, 1.05, 1.10, 1.20, 1.40, 0.80]
    cal = {f: reblur_delta(field, scale_psf(k_glob, f), k_glob, sigma)
           for f in ladder}
    print("\n[ladder] synthetic size jitter of the GLOBAL ePSF, this frame")
    print(f"  {'factor':>8}{'RMS/noise':>12}")
    for f in ladder:
        print(f"  x{f:<7.2f}{cal[f]:12.3f}")

    # monotone interpolation of |log factor| -> metric, for the inverse lookup
    up = sorted([f for f in ladder if f > 1.0])
    xs = np.array([cal[f] for f in up])
    ys = np.array(up)

    def equiv_jitter(v):
        if v <= xs[0]:
            return float(ys[0])
        if v >= xs[-1]:
            return float(ys[-1])
        return float(np.interp(v, xs, ys))

    # ---- the measurement ----------------------------------------------------
    print("\n[cells] each cell's ePSF vs the pooled global ePSF")
    print("        'split' = two ePSFs from disjoint halves of the SAME cell,")
    print("        i.e. the pure-noise floor this measurement cannot see below")
    print(f"  {'cell':>6}{'stars':>7}{'moment_x':>10}{'halfmax':>9}"
          f"{'elong':>8}{'RMS/noise':>11}{'split':>8}{'~jitter':>9}")
    rows = []
    for c in cells:
        v = reblur_delta(field, c["k"], k_glob, sigma)
        j = equiv_jitter(v)
        hm = fwhm_halfmax(c["k"])
        rows.append(dict(cell=f"{c['iy']},{c['ix']}", nstar=c["nstar"],
                         fwhm_x=c["fwhm_x"], fwhm_y=c["fwhm_y"],
                         fwhm_halfmax=hm, elong=c["elong"],
                         split_half=c["split_half"],
                         rms_over_noise=v, equiv_jitter=j))
        print(f"  {rows[-1]['cell']:>6}{c['nstar']:7d}{c['fwhm_x']:10.2f}"
              f"{hm:9.2f}{c['elong']:8.3f}{v:11.3f}"
              f"{c['split_half']:8.3f}{j:9.2f}")

    vals = np.array([r["rms_over_noise"] for r in rows])
    fwx = np.array([r["fwhm_x"] for r in rows])
    fwy = np.array([r["fwhm_y"] for r in rows])
    hmx = np.array([r["fwhm_halfmax"] for r in rows])
    v_med, v_max = float(np.median(vals)), float(vals.max())

    # NOISE FLOOR. A split-half compares two ~N/2-star ePSFs, so its RMS is
    # sqrt(2) x the noise of an N/2-star estimate = 2 x that of an N-star one.
    # 'cell vs global' compares an N-star cell against a ~16N-star global,
    # whose own noise is negligible -- so the floor on THAT comparison is
    # split_half / 2.
    sh = np.array([r["split_half"] for r in rows], dtype=float)
    sh = sh[np.isfinite(sh)]
    sh_med = float(np.median(sh)) if len(sh) else float("nan")
    floor = sh_med / 2.0
    excess = float(np.sqrt(max(v_med ** 2 - floor ** 2, 0.0)))

    # the corner-to-corner extreme: the largest baseline on the frame
    worst = max(
        ((i, j) for i in range(len(cells)) for j in range(len(cells)) if i < j),
        key=lambda ij: reblur_delta(field, cells[ij[0]]["k"],
                                    cells[ij[1]]["k"], sigma))
    v_pair = reblur_delta(field, cells[worst[0]]["k"], cells[worst[1]]["k"],
                          sigma)

    summary = dict(
        band=a.band, grid=a.grid, n_cells=len(cells),
        observed=str(cfg["observed"]), rival=str(cfg["rival"]),
        production_psf=str(cfg["psf"]),
        background_sigma=float(sigma),
        fwhm_global=[gx, gy], fwhm_production=[px, py],
        fwhm_halfmax_global=fwhm_halfmax(k_glob),
        fwhm_halfmax_production=fwhm_halfmax(k_prod),
        fwhm_halfmax_range=[float(np.nanmin(hmx)), float(np.nanmax(hmx))],
        fwhm_x_spread=float(fwx.max() - fwx.min()),
        fwhm_y_spread=float(fwy.max() - fwy.min()),
        fwhm_x_frac_spread=float((fwx.max() - fwx.min()) / fwx.mean()),
        split_half_median=sh_med,
        noise_floor_cell_vs_global=floor,
        rms_over_noise_excess_over_floor=excess,
        rms_over_noise_median=v_med,
        rms_over_noise_max=v_max,
        rms_over_noise_worst_pair=float(v_pair),
        equiv_jitter_median=equiv_jitter(v_med),
        equiv_jitter_max=equiv_jitter(v_max),
        equiv_jitter_worst_pair=equiv_jitter(v_pair),
        ladder={str(k): v for k, v in cal.items()},
        cells=rows,
        learnable_threshold_jitter=1.40,
    )
    out = a.out_dir / f"psf_spatial_{a.band}_g{a.grid}.json"
    out.write_text(json.dumps(summary, indent=2))
    np.save(a.out_dir / f"psf_cells_{a.band}_g{a.grid}.npy",
            np.stack([c["k"] for c in cells]))
    fits.PrimaryHDU(k_glob).writeto(
        a.out_dir / f"psf_global_{a.band}.fits", overwrite=True)

    print("\n" + "=" * 72)
    print(f"VERDICT -- {a.band}, {a.grid}x{a.grid} grid over {img.shape[0]}^2")
    print("=" * 72)
    print(f"  moment width across cells  {fwx.min():.2f} .. {fwx.max():.2f} px "
          f"({100 * summary['fwhm_x_frac_spread']:.1f}% spread)")
    print(f"  half-max FWHM              {np.nanmin(hmx):.2f} .. "
          f"{np.nanmax(hmx):.2f} px   (production PSF "
          f"{summary['fwhm_halfmax_production']:.2f})")
    print(f"  cell vs global             RMS/noise median {v_med:.3f}  "
          f"max {v_max:.3f}")
    print(f"  SPLIT-HALF NOISE FLOOR     {sh_med:.3f} -> floor on the above "
          f"{floor:.3f}")
    print(f"  excess over the floor      {excess:.3f}  "
          f"(= sqrt(median^2 - floor^2))")
    print(f"  worst cell PAIR            RMS/noise {v_pair:.3f}")
    print(f"  equivalent size jitter     median x{summary['equiv_jitter_median']:.2f}"
          f"   max x{summary['equiv_jitter_max']:.2f}"
          f"   worst pair x{summary['equiv_jitter_worst_pair']:.2f}")
    print(f"  learnable threshold        x1.40  (RMS/noise {cal[1.40]:.3f})")
    if v_med <= floor * 1.2:
        verdict = ("NOT MEASURABLE -- cell-to-cell scatter is at the "
                   "split-half noise floor;\n      this grid cannot show "
                   "spatial variation at all, real or not")
    elif v_max >= cal[1.40]:
        verdict = "ABOVE -- PSF conditioning has signal to learn"
    else:
        verdict = ("BELOW -- real variation is resolved but sits under "
                   "the learnability floor")
    print(f"  --> {verdict}")
    print(f"\n[out] {out}")


if __name__ == "__main__":
    main()
