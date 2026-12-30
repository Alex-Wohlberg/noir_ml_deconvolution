"""
dataset_diagnostics.py

The eight-figure sweep over a patch dataset. A rewrite of the July script that
produced diagnostics/00_*.png ... 07_*.png; that script was not kept, so this
one is reconstructed from the figures and re-expressed in the current
vocabulary (observed / ideal, never blurry / sharp) and the current dataset
layout. See the NOTE on figure 03 for the one place the original could not be
reproduced exactly.

Each figure answers one question that the generation log cannot:

  00 example pairs        do the pairs look like a pair? (asinh stretch)
  01 histograms           where does the normalization put the data, and how
                          much of it sits past the clip ceiling?
  02 outlier audit        per-patch max vs per-patch 99.9th percentile. Points
                          far above the unit line are patches whose max is set
                          by one hot pixel -- a per-patch min-max hazard.
  03 autocorrelation      how far do pixels know about each other? THE
                          architecture argument: the ideal has a correlation
                          half-width of ~0 px, so there is no multi-scale
                          structure for a U-Net pyramid to pool over, and
                          downsampling would destroy the point-source
                          statistics that matter. Hence the flat dilated CNN.
  04 power spectra        the same argument in frequency: a flat ideal spectrum
                          is white / point-like. The right panel is the
                          effective MTF; where it is ~0 the network must invent
                          the frequencies, and that is where hallucination
                          risk lives.
  05 sparsity             what fraction of each ideal patch is above 3/5/10
                          sigma -- the distribution the prior must model.
  06 source stats         counts per patch, nearest-neighbour separation
                          against the PSF width (the blend/confusion budget),
                          and the source brightness dynamic range.
  07 flux conservation    per-patch sum(observed) vs sum(ideal). A ratio far
                          from 1 means the PSF is not unit-normalized, the
                          gain/sky fit is off, or flux is leaking across patch
                          edges.

Two dataset layouts are auto-detected:

  modern   <dir>/norm.json + <dir>/{split}_{observed,ideal}.npy, stored in
           asinh z-space. Figures 01-02 use z (that is what the network sees
           and what clips); 03-07 invert each channel with ITS OWN norm entry
           -- the two channels do not share a normalization -- and work in
           physical flux.
  legacy   <dir>/{observed,ideal}_patches.npy, or the original
           <dir>/{blurry,sharp}_patches.npy, stored min-max normalized. There
           the stored values are both "what the network sees" and (up to one
           global constant) flux, so the two domains coincide; --scale sets the
           clip ceiling.

Detection in figure 06 goes through benchmark_eval.detect_and_measure, the same
path every solver is scored with, so the source population reported here is the
one the benchmark actually sees.

Run:
  python dataset_diagnostics.py --data-dir data/f555_sim --out-dir diag_f555
  python dataset_diagnostics.py --data-dir patches --scale 0.7 --psf psf_true.fits
"""

import argparse
import json
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmark_eval import sky_stats, detect_and_measure

FIGURES = ["00_example_pairs", "01_histograms", "02_outlier_audit",
           "03_autocorrelation", "04_power_spectra", "05_sparsity",
           "06_source_stats", "07_flux_conservation"]


# ----------------------------------------------------------------------------
# loading
# ----------------------------------------------------------------------------
def inv_asinh(z, p):
    """z -> physical flux, the exact inverse of gen_data's forward map."""
    return p["median"] + p["beta"] * np.sinh(z * (p["hi_s"] - p["lo_s"]) + p["lo_s"])


def _subsample(n, cap):
    """Evenly spaced indices, so a subsample still spans the whole field."""
    if n <= cap:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, cap).astype(int))


def load_dataset(d, split, cap, scale):
    """Returns (net, flux, ceiling, layout).

    net   (N,H,W) what the network sees -- z for modern, min-max for legacy
    flux  (N,H,W) physical flux
    both as dicts keyed "observed" / "ideal".
    """
    D = Path(d)
    if (D / "norm.json").exists():
        norm = json.loads((D / "norm.json").read_text())
        net, flux = {}, {}
        for ch in ("observed", "ideal"):
            f = D / f"{split}_{ch}.npy"
            if not f.exists():
                raise SystemExit(f"missing {f} (try --split train)")
            a = np.load(f, mmap_mode="r")
            idx = _subsample(len(a), cap)
            z = np.asarray(a[idx], dtype=np.float64)
            z = z.reshape(len(idx), z.shape[-2], z.shape[-1])   # drop channel dim
            net[ch] = z
            flux[ch] = inv_asinh(z, norm[ch])                   # each with ITS OWN norm
        return net, flux, 1.0, "modern (asinh z-space)"

    names = {"observed": ("observed_patches.npy", "blurry_patches.npy"),
             "ideal": ("ideal_patches.npy", "sharp_patches.npy")}
    net = {}
    for ch, cands in names.items():
        hit = next((D / c for c in cands if (D / c).exists()), None)
        if hit is None:
            raise SystemExit(f"{D}: no norm.json and no {' or '.join(cands)}")
        a = np.load(hit, mmap_mode="r")
        idx = _subsample(len(a), cap)
        v = np.asarray(a[idx], dtype=np.float64)
        net[ch] = v.reshape(len(idx), v.shape[-2], v.shape[-1])
    # min-max normalized: linear in flux, so the two domains differ by one
    # global constant that cancels in every ratio plotted below.
    return net, dict(net), scale, "legacy (min-max normalized)"


# ----------------------------------------------------------------------------
# shared helpers
# ----------------------------------------------------------------------------
def radial_profile(img, centre=None):
    """Mean of a 2-D map in integer-radius bins. Returns (r, profile).

    `centre` defaults to (H//2, W//2), the fftshift convention. It must be
    passed explicitly for a PSF, whose peak is not necessarily at the array
    centre -- psf_true.fits, for one, peaks at (24, 22) of 31x31.
    """
    H, W = img.shape
    cy, cx = centre if centre is not None else (H // 2, W // 2)
    y, x = np.indices((H, W))
    r = np.rint(np.hypot(y - cy, x - cx)).astype(int)
    tot = np.bincount(r.ravel(), img.ravel())
    cnt = np.bincount(r.ravel())
    keep = cnt > 0
    return np.nonzero(keep)[0], tot[keep] / cnt[keep]


def mean_power(p):
    """Patch-averaged 2-D power spectrum, DC removed, fftshifted."""
    q = p - p.mean(axis=(1, 2), keepdims=True)
    F = np.fft.fft2(q)
    return np.fft.fftshift((F * np.conj(F)).real.mean(axis=0))


def mean_acf(p, max_lag):
    """Patch-averaged autocorrelation, each patch normalized to 1 at zero lag.

    NOTE the original 03_autocorrelation.png plotted a curve whose zero-lag
    values were 0.25 (ideal) and 0.90 (observed) rather than 1.0, so it used
    some other normalization that the figure alone does not determine. This is
    the standard definition. The number the argument rests on -- the half-width,
    ~0 px for the ideal against ~2 px for the observed -- is a property of the
    curve's SHAPE and is unaffected by the choice.
    """
    q = p - p.mean(axis=(1, 2), keepdims=True)
    F = np.fft.fft2(q)
    acf = np.fft.ifft2((F * np.conj(F)).real).real                  # circular ACF
    acf = acf / acf[:, :1, :1]                                      # per patch -> 1 at 0
    r, prof = radial_profile(np.fft.fftshift(acf, axes=(1, 2)).mean(axis=0))
    keep = r <= max_lag
    return r[keep], prof[keep]


def half_width(r, prof, level=0.5):
    """First crossing of `level`, linearly interpolated. 0.0 = decays within 1 px."""
    below = np.nonzero(prof < level)[0]
    if not len(below) or below[0] == 0:
        return 0.0
    i = below[0]
    y0, y1 = prof[i - 1], prof[i]
    return float(r[i - 1] + (y0 - level) / max(y0 - y1, 1e-30) * (r[i] - r[i - 1]))


def stretch(img):
    """asinh display stretch, 1-99.5 percentile, as in the original figure 00."""
    lo, hi = np.percentile(img, [1.0, 99.5])
    beta = max((hi - lo) / 30.0, 1e-30)
    s = np.arcsinh((img - lo) / beta)
    return s, np.arcsinh(0.0), np.arcsinh((hi - lo) / beta)


def save(fig, out_dir, name, dpi):
    path = Path(out_dir) / f"{name}.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    print(f"  wrote {path}")


# ----------------------------------------------------------------------------
# the eight figures
# ----------------------------------------------------------------------------
def fig00_example_pairs(flux, args):
    n = min(args.examples, len(flux["ideal"]))
    idx = _subsample(len(flux["ideal"]), n)
    fig, ax = plt.subplots(2, n, figsize=(3.6 * n, 8.2))
    ax = np.atleast_2d(ax).reshape(2, n)
    for j, i in enumerate(idx):
        for row, ch in enumerate(("observed", "ideal")):
            s, vmin, vmax = stretch(flux[ch][i])
            ax[row, j].imshow(s, cmap="gray", vmin=vmin, vmax=vmax,
                              origin="lower", interpolation="nearest")
            ax[row, j].set_title(f"{ch}\npatch {i}", fontsize=9)
            ax[row, j].set_xticks([]); ax[row, j].set_yticks([])
    fig.suptitle("Example pairs (asinh stretch, 1-99.5 percentile)", fontsize=13)
    fig.tight_layout()
    # the two-line titles need room the square imshow boxes do not leave on
    # their own; without this the lower row's title sits on the upper image.
    fig.subplots_adjust(hspace=0.18, top=0.89)
    save(fig, args.out_dir, FIGURES[0], args.dpi)


def fig01_histograms(net, ceiling, args):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    print("\n[01] clipping")
    for a, ch in zip(ax, ("ideal", "observed")):
        v = net[ch].ravel()
        frac = float(np.mean(v > ceiling))
        p999 = float(np.percentile(v, 99.9))
        a.hist(v, bins=200, log=True, color="steelblue")
        a.axvline(0.0, color="k", ls=":", label="SKY=0.0")
        a.axvline(ceiling, color="crimson", ls="--", label=f"CEILING={ceiling:g}")
        a.axvline(p999, color="darkorange", ls="-.", label=f"99.9th pct = {p999:.4g}")
        a.set_title(f"{ch}: pixel values (frac > ceiling: {frac:.3g})", fontsize=11)
        a.set_xlabel("pixel value"); a.set_ylabel("count (log)")
        a.legend(fontsize=8)
        print(f"  {ch:<9} 99.9th pct {p999:11.5g}   "
              f"frac > ceiling {frac:.3g}   max {v.max():.5g}")
    fig.suptitle("Where does normalization put the data? "
                 "(everything right of CEILING gets clipped)", fontsize=13)
    fig.tight_layout()
    save(fig, args.out_dir, FIGURES[1], args.dpi)


def fig02_outlier_audit(net, ceiling, args):
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.4))
    print("\n[02] per-patch max / 99.9th percentile (a hot-pixel-dominated max)")
    for a, ch in zip(ax, ("ideal", "observed")):
        p = net[ch]
        mx = p.max(axis=(1, 2))
        q = np.percentile(p, 99.9, axis=(1, 2))
        good = (mx > 0) & (q > 0)
        a.loglog(q[good], mx[good], ".", ms=4, color="tab:blue")
        lim = [min(q[good].min(), mx[good].min()), max(q[good].max(), mx[good].max())]
        a.plot(lim, lim, "k:", lw=1, label="max = 99.9th pct")
        a.axhline(ceiling, color="crimson", ls="--", lw=1, label=f"CEILING={ceiling:g}")
        a.set_xlabel("per-patch 99.9th percentile"); a.set_ylabel("per-patch max")
        # short per-axes titles; the explanation goes in the suptitle, because
        # the original's two long titles collided over the figure centre.
        a.set_title(ch, fontsize=11)
        a.legend(fontsize=8, loc="lower right")
        print(f"  {ch:<9} median max/p99.9 ratio {np.median(mx[good]/q[good]):8.3f}   "
              f"patches with max > ceiling: {int(np.sum(mx > ceiling))}")
    fig.suptitle("Outlier audit (points far above the line = per-patch min-max hazard)",
                 fontsize=13)
    fig.tight_layout()
    save(fig, args.out_dir, FIGURES[2], args.dpi)


def fig03_autocorrelation(flux, args):
    fig, a = plt.subplots(figsize=(9, 6))
    print("\n[03] spatial autocorrelation")
    for ch, c in (("ideal", "tab:blue"), ("observed", "tab:orange")):
        r, prof = mean_acf(flux[ch], args.max_lag)
        hw = half_width(r, prof)
        a.plot(r, prof, "o-", ms=4, color=c, label=f"{ch} (half-width ~ {hw:.1f} px)")
        print(f"  {ch:<9} half-width {hw:5.2f} px   lag1 {prof[1]:+.4f}   "
              f"lag2 {prof[2]:+.4f}")
    a.axhline(0.5, color="k", ls=":", lw=0.8)
    a.axhline(0.0, color="k", lw=0.8)
    a.set_xlabel("lag (pixels)"); a.set_ylabel("normalized autocorrelation")
    a.set_title("Spatial autocorrelation: how far do pixels 'know about' each other?\n"
                "(ideal curve = correlation length the DENOISER actually sees)",
                fontsize=12)
    a.legend()
    fig.tight_layout()
    save(fig, args.out_dir, FIGURES[3], args.dpi)


def fig04_power_spectra(flux, args):
    r_i, P_i = radial_profile(mean_power(flux["ideal"]))
    r_o, P_o = radial_profile(mean_power(flux["observed"]))
    n = min(len(r_i), len(r_o))
    sl = slice(1, n)                                    # drop DC

    fig, ax = plt.subplots(1, 2, figsize=(13.5, 5))
    ax[0].loglog(r_i[sl], P_i[sl], color="tab:blue", label="ideal")
    ax[0].loglog(r_o[sl], P_o[sl], color="tab:orange", label="observed")
    ax[0].set_xlabel("spatial frequency (cycles / patch)"); ax[0].set_ylabel("power")
    ax[0].set_title("Radially averaged power spectra\n"
                    "(flat ideal spectrum = white/point-like, no large-scale structure)",
                    fontsize=11)
    ax[0].legend()

    mtf = np.sqrt(np.maximum(P_o[sl], 0) / np.maximum(P_i[sl], 1e-300))
    ax[1].semilogy(r_i[sl], mtf, color="tab:blue")
    ax[1].set_xlabel("spatial frequency (cycles / patch)")
    ax[1].set_ylabel("|MTF| ~ sqrt(P_observed / P_ideal)")
    ax[1].set_title("Effective PSF transfer function\n"
                    "(frequencies where this ~ 0 are in the null space:\n"
                    "the network must invent them -- hallucination risk lives here)",
                    fontsize=11)

    # how flat is flat: the ideal spectrum's spread over the band
    band = P_i[sl]
    print("\n[04] power spectra")
    print(f"  ideal spectrum p10/p90 ratio {np.percentile(band, 90)/np.percentile(band, 10):8.3f}"
          "   (1 = perfectly flat/white)")
    half = len(mtf) // 2
    print(f"  MTF at Nyquist/2 {mtf[half]:.4f}   at the band edge {mtf[-1]:.4f}")
    fig.tight_layout()
    save(fig, args.out_dir, FIGURES[4], args.dpi)


def fig05_sparsity(flux, args):
    p = flux["ideal"]
    fig, a = plt.subplots(figsize=(9.5, 6))
    print("\n[05] sparsity of the ideal targets")
    stats = np.array([sky_stats(p[j]) for j in range(len(p))])   # once per patch
    degen = float(np.mean(stats[:, 1] <= 0))

    if degen > 0.5:
        # A catalogue-rendered ideal sits on EXACT zeros, so sigma-clipping the
        # background converges to sigma = 0 and every k gives the same cut. That
        # is a fact about the target, not a failure: the quantity that means
        # something here is the zero floor itself.
        pct = 100.0 * np.mean(p > 0, axis=(1, 2))
        a.hist(pct, bins=60, color="tab:blue",
               label=f"nonzero pixels (median {np.median(pct):.2f}%)")
        a.set_title("Sparsity of the ideal targets\n"
                    f"({100*degen:.0f}% of patches have a sigma-clipped sigma of 0 -- an "
                    "exact-zero\nfloor, so sigma thresholds degenerate; "
                    "showing the nonzero fraction instead)", fontsize=11)
        print(f"  {100*degen:.1f}% of patches have sigma = 0 (exact-zero floor); "
              "sigma thresholds are degenerate")
        print(f"  nonzero pixels   median {np.median(pct):6.2f}%   "
              f"p10 {np.percentile(pct, 10):6.2f}%   p90 {np.percentile(pct, 90):6.2f}%")
    else:
        for k, c in zip(args.sigmas, ("tab:blue", "tab:orange", "tab:green")):
            thr = (stats[:, 0] + k * stats[:, 1])[:, None, None]
            pct = 100.0 * np.mean(p > thr, axis=(1, 2))
            a.hist(pct, bins=60, alpha=0.75, color=c,
                   label=f"> {k:g}sigma (median {np.median(pct):.2f}%)")
            print(f"  > {k:4g} sigma   median {np.median(pct):6.2f}%   "
                  f"p10 {np.percentile(pct, 10):6.2f}%   p90 {np.percentile(pct, 90):6.2f}%")
        a.set_title("Sparsity of the ideal targets\n"
                    "(this is the distribution the diffusion prior must model)",
                    fontsize=12)
    a.set_xlabel("% of pixels above threshold (per ideal patch)")
    a.set_ylabel("number of patches")
    a.legend()
    fig.tight_layout()
    save(fig, args.out_dir, FIGURES[5], args.dpi)


def fig06_source_stats(flux, args):
    from scipy.spatial import cKDTree

    p = flux["ideal"]
    idx = _subsample(len(p), args.detect_patches)
    counts, seps, peaks = [], [], []
    for i in idx:
        img = p[i]
        pos, _ = detect_and_measure(img, args.nsigma)        # the canonical path
        counts.append(len(pos))
        if len(pos):
            peaks.append(img[pos[:, 1].astype(int), pos[:, 0].astype(int)])
        if len(pos) > 1:
            d, _ = cKDTree(pos).query(pos, k=2)
            seps.append(d[:, 1])
    counts = np.asarray(counts)
    seps = np.concatenate(seps) if seps else np.zeros(0)
    peaks = np.concatenate(peaks) if peaks else np.zeros(0)
    peaks = peaks[peaks > 0]

    H = p.shape[1]
    fig, ax = plt.subplots(1, 3, figsize=(16.5, 4.6))
    ax[0].hist(counts, bins=30, color="seagreen")
    ax[0].set_xlabel(f"sources per {H}x{H} patch"); ax[0].set_ylabel("count")
    ax[0].set_title(f"Source counts (median {int(np.median(counts))})", fontsize=11)

    ax[1].hist(seps, bins=np.arange(0, 10.5, 0.25), color="slateblue")
    ax[1].axvline(args.psf_width, color="crimson", ls="--",
                  label=f"~PSF width ({args.psf_width:g} px):\n"
                        "pairs left of this are blended in the observed")
    ax[1].set_xlabel("nearest-neighbor separation (px)"); ax[1].set_ylabel("count")
    ax[1].set_title("Crowding / blend ambiguity", fontsize=11)
    ax[1].legend(fontsize=8)

    ax[2].hist(np.log10(peaks), bins=40, color="chocolate")
    ax[2].set_xlabel("log10(peak value)"); ax[2].set_ylabel("count")
    ax[2].set_title("Source brightness dynamic range", fontsize=11)

    print(f"\n[06] source population ({len(idx)} patches, {args.nsigma:g} sigma)")
    print(f"  sources / patch      median {np.median(counts):.0f}   "
          f"p10 {np.percentile(counts, 10):.0f}   p90 {np.percentile(counts, 90):.0f}")
    if len(seps):
        blend = 100.0 * np.mean(seps < args.psf_width)
        print(f"  nearest neighbour    median {np.median(seps):.2f} px   "
              f"{blend:.1f}% closer than the {args.psf_width:g} px PSF -> blended")
    if len(peaks):
        print(f"  peak dynamic range   {peaks.max()/peaks.min():.4g}x "
              f"(min {peaks.min():.4g}, max {peaks.max():.4g})")
    fig.tight_layout()
    save(fig, args.out_dir, FIGURES[6], args.dpi)


def fig07_flux_conservation(flux, args):
    so = flux["observed"].sum(axis=(1, 2))
    si = flux["ideal"].sum(axis=(1, 2))
    good = si > 0
    ratio = so[good] / si[good]
    med = float(np.median(ratio))
    slope = float(np.sum(so[good] * si[good]) / np.sum(si[good] ** 2))

    fig, ax = plt.subplots(1, 2, figsize=(13.5, 5))
    ax[0].plot(si[good], so[good], ".", ms=4, color="tab:blue")
    lim = [0, max(si[good].max(), so[good].max())]
    ax[0].plot(lim, lim, "k:", lw=1, label="unit slope")
    ax[0].set_xlabel("ideal total flux"); ax[0].set_ylabel("observed total flux")
    ax[0].set_title("Per-patch flux: observed vs ideal", fontsize=11)
    ax[0].legend(fontsize=8)

    ax[1].hist(ratio, bins=60, color="teal")
    ax[1].axvline(1.0, color="k", ls=":", lw=1)
    ax[1].set_xlabel("observed / ideal flux ratio"); ax[1].set_ylabel("count")
    ax[1].set_title(f"Flux ratio (median {med:.4f})\n"
                    "systematic offset != 1 -> PSF not unit-normalized, gain/sky fit\n"
                    "off, or flux leaking across patch edges", fontsize=11)

    print("\n[07] flux conservation")
    print(f"  through-origin slope {slope:.4f}   median ratio {med:.4f}   "
          f"p10 {np.percentile(ratio, 10):.4f}  p90 {np.percentile(ratio, 90):.4f}")
    print(f"  correlation          {np.corrcoef(si[good], so[good])[0, 1]:.4f}")
    fig.tight_layout()
    save(fig, args.out_dir, FIGURES[7], args.dpi)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split", default="val", help="modern layout only")
    ap.add_argument("--out-dir", default="diagnostics_out")
    ap.add_argument("--max-patches", type=int, default=4000,
                    help="cap for the whole-dataset figures (evenly spaced)")
    ap.add_argument("--detect-patches", type=int, default=1200,
                    help="cap for figure 06, which runs the detector per patch")
    ap.add_argument("--examples", type=int, default=4, help="columns in figure 00")
    ap.add_argument("--scale", type=float, default=0.7,
                    help="clip ceiling for the legacy min-max layout")
    ap.add_argument("--max-lag", type=int, default=20, help="figure 03 x-range")
    ap.add_argument("--sigmas", type=float, nargs=3, default=[3.0, 5.0, 10.0],
                    help="figure 05 thresholds")
    ap.add_argument("--nsigma", type=float, default=3.0, help="figure 06 detection")
    ap.add_argument("--psf", default=None,
                    help="PSF FITS; sets figure 06's blend line from its FWHM")
    ap.add_argument("--psf-width", type=float, default=4.5,
                    help="blend line in px, if --psf is not given")
    ap.add_argument("--only", nargs="+", default=None,
                    help="run a subset, by number: --only 03 04")
    ap.add_argument("--dpi", type=int, default=115)
    ap.add_argument("--force", action="store_true",
                    help="overwrite existing figures in --out-dir")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    clash = [f for f in FIGURES if (out / f"{f}.png").exists()]
    if clash and not args.force:
        raise SystemExit(f"{out} already holds {len(clash)} of these figures "
                         f"({clash[0]}.png ...). Pass --force to overwrite, or "
                         f"pick another --out-dir. (diagnostics/ is the July "
                         f"archive -- do not overwrite it.)")

    if args.psf:
        from astropy.io import fits
        k = np.asarray(fits.getdata(args.psf), dtype=np.float64)
        k = k / k.max()
        peak = np.unravel_index(k.argmax(), k.shape)
        fwhm = 2.0 * half_width(*radial_profile(k, centre=peak))
        if fwhm <= 0:
            raise SystemExit(f"{args.psf}: could not measure a FWHM (peak {peak}); "
                             "pass --psf-width instead")
        args.psf_width = fwhm
        print(f"PSF {args.psf}: peak at {peak}, FWHM ~ {fwhm:.2f} px")

    net, flux, ceiling, layout = load_dataset(args.data_dir, args.split,
                                              args.max_patches, args.scale)
    n, H, W = flux["ideal"].shape
    print(f"=== {args.data_dir} ===")
    print(f"layout: {layout}")
    print(f"patches: {n} of shape {H}x{W}   ceiling: {ceiling:g}")

    want = set(args.only) if args.only else None
    todo = [(f, fn) for f, fn in zip(FIGURES, [
        lambda: fig00_example_pairs(flux, args),
        lambda: fig01_histograms(net, ceiling, args),
        lambda: fig02_outlier_audit(net, ceiling, args),
        lambda: fig03_autocorrelation(flux, args),
        lambda: fig04_power_spectra(flux, args),
        lambda: fig05_sparsity(flux, args),
        lambda: fig06_source_stats(flux, args),
        lambda: fig07_flux_conservation(flux, args),
    ]) if want is None or f.split("_")[0] in want]

    for name, fn in todo:
        fn()
    print(f"\nWrote {len(todo)} figures to {out}/")


if __name__ == "__main__":
    main()
