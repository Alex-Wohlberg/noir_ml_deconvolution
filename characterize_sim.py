#!/usr/bin/env python
"""Recover a simulator's conventions from its artifacts alone.

WHY.  We do not have the code that renders the simulated frames, but we have
its inputs (`stars.dat`) and its outputs (`*_truth.fits`, `*_conv.fits`).  The
generator is therefore characterizable by measurement -- the same move that
recovered the PSF by Fourier division (1.7% forward residual against the
ePSF's 72%, CLAUDE.md Phase 1).

WHAT IT MEASURES, per (truth, conv) pair:
  A  units / exposure-time convention, from the headers
  B  RENDER CONVENTION -- px per catalogue star, negative pixels, and the
     radial profile of an isolated source.  This is the one that decides
     whether `truth` is a delta-function catalogue render or something that
     has already been convolved (e.g. by a drizzle kernel).
  C  the faint cutoff and the luminosity function's shape
  D  the PSF, by Fourier division conv/truth
  E  the sky pedestal and the NOISE MODEL, from the forward residual:
     Var(resid | mu) = mu/gain + sigma_read^2 is a straight line in mu, so a
     linear fit returns the simulator's gain and read noise directly.  This is
     what the band-noise gap (sim undershoots real by 33-49% in F435W) needs.

Nothing here needs a GPU or a checkpoint.
"""
import argparse
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy import ndimage


def read_image(path):
    """First 2-D image in the file, plus the headers that matter."""
    with fits.open(path) as hd:
        meta = {}
        for h in hd:
            for k in ("EXPTIME", "PHOTFLAM", "PHOTZPT", "BUNIT", "CCDGAIN",
                      "D001KERN", "D001PIXF", "NDRIZIM", "DRIZCORR"):
                if k in h.header and k not in meta:
                    meta[k] = h.header[k]
        for h in hd:
            if h.data is not None and h.data.ndim == 2:
                return np.asarray(h.data, dtype=np.float64), meta
    raise SystemExit(f"no 2-D image in {path}")


def sigma_clipped(a, n=5, k=3.0):
    a = a[np.isfinite(a)]
    for _ in range(n):
        m, s = np.median(a), a.std()
        if s == 0:
            break
        a = a[np.abs(a - m) < k * s]
    return float(np.median(a)), float(a.std())


# --------------------------------------------------------------------------
def part_A_units(name, meta):
    print(f"\n--- A. units / exposure convention [{name}] ---")
    for k, v in meta.items():
        print(f"  {k:9s} {v}")
    bu = str(meta.get("BUNIT", "?"))
    et = meta.get("EXPTIME")
    if "/S" in bu.upper() and et:
        print(f"  => per-SECOND units; multiply by EXPTIME={et} for electrons")
    elif et:
        print(f"  => total-ELECTRON units over EXPTIME={et}")
    if meta.get("D001KERN"):
        print(f"  !! DRIZZLED with kernel {meta['D001KERN']!r}, "
              f"NDRIZIM={meta.get('NDRIZIM')} -- the frame has already been "
              f"resampled; a 'truth' in this frame is NOT a delta render")


def part_B_render(truth):
    """Is `truth` a delta-function catalogue render, or already convolved?"""
    print("\n--- B. render convention ---")
    nz = truth != 0
    neg = truth < 0
    print(f"  shape {truth.shape}  nonzero {nz.mean():.4f}  "
          f"negative {neg.mean():.6f}")
    print(f"  min {truth.min():.4g}  max {truth.max():.4g}")
    pos = truth[truth > 0]
    if pos.size:
        print(f"  min POSITIVE {pos.min():.4g}  "
              f"dynamic range {pos.max()/pos.min():.3g}")

    # Connected components of the nonzero mask: a delta render gives
    # ~1 px per blob; anything convolved gives a multi-pixel footprint.
    lab, n = ndimage.label(nz)
    if n:
        sizes = np.bincount(lab.ravel())[1:]
        print(f"  nonzero blobs {n}  median size {np.median(sizes):.1f} px  "
              f"mean {sizes.mean():.1f}  max {sizes.max()}")
        print(f"  VERDICT: {'DELTA render (1 px/source)' if np.median(sizes) <= 1.5 else 'CONVOLVED/SPREAD render'}")

    # Radial profile around the brightest isolated peak.
    yx = np.unravel_index(np.argmax(truth), truth.shape)
    r = 6
    if all(r < c < s - r for c, s in zip(yx, truth.shape)):
        cut = truth[yx[0] - r:yx[0] + r + 1, yx[1] - r:yx[1] + r + 1]
        pk = cut[r, r]
        print(f"  brightest source at {yx}, peak {pk:.4g}; "
              f"central row / peak:")
        print("   ", "  ".join(f"{v/pk:+.3f}" for v in cut[r]))
        core = cut[r - 1:r + 2, r - 1:r + 2].sum()
        print(f"  concentration (centre px / 3x3) {pk/core:.4f}  "
              f"(1.000 = a true delta)")


def part_C_lf(truth, cat_mag=None):
    print("\n--- C. faint cutoff / luminosity function ---")
    pos = truth[truth > 0]
    if pos.size < 100:
        print("  too few positive pixels"); return
    qs = [0, 0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 1.0]
    print("  positive-pixel quantiles:")
    for q in qs:
        print(f"    p{q*100:<7.3f} {np.quantile(pos, q):.6g}")
    # A hard faint cutoff shows as a pile-up in the lowest decile.
    lo = np.quantile(pos, 0.02)
    frac_at_floor = float((pos < lo * 1.05).mean())
    print(f"  fraction within 5% of the 2nd-percentile value: "
          f"{frac_at_floor:.4f}")
    if cat_mag is not None:
        print(f"  catalogue mag range {cat_mag.min():.3f} .. {cat_mag.max():.3f}"
              f"  (n={cat_mag.size})")


def part_D_psf(truth, conv, half=8, tile=1024):
    """Recover the PSF by Fourier division on a central tile."""
    print("\n--- D. PSF by Fourier division (conv / truth) ---")
    cy, cx = truth.shape[0] // 2, truth.shape[1] // 2
    h = tile // 2
    sl = (slice(cy - h, cy + h), slice(cx - h, cx + h))
    T, C = truth[sl], conv[sl]
    # subtract each tile's own sky so the DC term does not dominate
    T = T - sigma_clipped(T)[0]
    C = C - sigma_clipped(C)[0]
    FT, FC = np.fft.fft2(T), np.fft.fft2(C)
    reg = 1e-3 * (np.abs(FT) ** 2).mean()
    K = np.real(np.fft.ifft2(FC * np.conj(FT) / (np.abs(FT) ** 2 + reg)))
    K = np.fft.fftshift(K)
    k = K[h - half:h + half + 1, h - half:h + half + 1]
    s = k.sum()
    print(f"  recovered kernel sum {s:.4f} over {k.shape} "
          f"(=> gain ~ {s:.4f} if the PSF is unit-sum)")
    kn = k / s if s != 0 else k
    print(f"  central row (normalised):")
    print("   ", "  ".join(f"{v:+.4f}" for v in kn[half]))
    # second moment -> an effective Gaussian sigma
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    w = np.clip(kn, 0, None); w = w / w.sum()
    sig = float(np.sqrt((w * (yy ** 2 + xx ** 2)).sum() / 2))
    print(f"  effective sigma {sig:.3f} px  (FWHM {2.355*sig:.3f} px)")
    return k / (s if s != 0 else 1.0)


def part_E_noise(truth, conv, psf, tile=1024):
    """Sky and noise model from the forward residual."""
    print("\n--- E. sky pedestal and noise model ---")
    cy, cx = truth.shape[0] // 2, truth.shape[1] // 2
    h = tile // 2
    sl = (slice(cy - h, cy + h), slice(cx - h, cx + h))
    T, C = truth[sl], conv[sl]
    model = ndimage.convolve(T, psf, mode="reflect")
    # fit C ~ g*model + s on block means so noise averages down
    nb = 32
    bm = model[:nb * (h * 2 // nb), :nb * (h * 2 // nb)].reshape(
        h * 2 // nb, nb, h * 2 // nb, nb).mean(axis=(1, 3))
    bc = C[:nb * (h * 2 // nb), :nb * (h * 2 // nb)].reshape(
        h * 2 // nb, nb, h * 2 // nb, nb).mean(axis=(1, 3))
    g, s = np.polyfit(bm.ravel(), bc.ravel(), 1)
    print(f"  block-mean fit  conv = {g:.4f} * (psf*truth) + {s:.4f}")
    resid = C - (g * model + s)
    rm, rs = sigma_clipped(resid)
    cs = sigma_clipped(C)
    print(f"  residual  median {rm:.4g}  clipped sigma {rs:.4g}")
    print(f"  conv frame sky {cs[0]:.4g}  sigma {cs[1]:.4g}   "
          f"=> residual/sky-sigma {rs/max(cs[1],1e-12):.3f}")

    # Var(resid | mu) = mu/gain + read^2 : bin by the noiseless model level.
    mu = (g * model + s).ravel()
    e = resid.ravel()
    qs = np.unique(np.quantile(mu, np.linspace(0, 1, 13)))
    idx = np.digitize(mu, qs) - 1
    mb, vb = [], []
    for b in range(len(qs) - 1):
        m = idx == b
        if m.sum() < 500:
            continue
        mb.append(mu[m].mean()); vb.append(e[m].var())
    mb, vb = np.array(mb), np.array(vb)
    if mb.size >= 3:
        a, b0 = np.polyfit(mb, vb, 1)
        pred = a * mb + b0
        r2 = 1 - ((vb - pred) ** 2).sum() / ((vb - vb.mean()) ** 2).sum()
        print(f"  Var = {a:.4g}*mu + {b0:.4g}   R2={r2:.3f}")
        if a > 0:
            print(f"    => effective gain {1/a:.3f} e-/ADU-equivalent")
        if b0 > 0:
            print(f"    => read-noise floor {np.sqrt(b0):.4g}")
        else:
            print(f"    => NEGATIVE intercept: no read-noise floor; the "
                  f"residual is sub-Poisson at the sky level")
        print(f"  {'model level':>14} {'Var(resid)':>14} {'Poisson mu':>14} "
              f"{'ratio':>8}")
        for m, v in zip(mb, vb):
            print(f"  {m:14.5g} {v:14.5g} {m:14.5g} "
                  f"{v/max(abs(m),1e-12):8.3f}")
    return rs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", required=True)
    ap.add_argument("--conv", required=True)
    ap.add_argument("--cat", help="stars.dat, if it exists for this pair")
    ap.add_argument("--cat-col", default="F435W")
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--name", default="")
    args = ap.parse_args()

    truth, mt = read_image(args.truth)
    conv, mc = read_image(args.conv)
    print("=" * 72)
    print(f"{args.name or Path(args.truth).stem}")
    print("=" * 72)
    part_A_units("truth", mt)
    part_A_units("conv", mc)

    cat_mag = None
    if args.cat:
        rows = np.genfromtxt(args.cat, names=True)
        cat_mag = rows[args.cat_col]
        nstar = cat_mag.size
        nz = int((truth != 0).sum())
        print(f"\n  catalogue {nstar} stars; truth has {nz} nonzero px "
              f"=> {nz/nstar:.3f} px per star")

    part_B_render(truth)
    part_C_lf(truth, cat_mag)
    psf = part_D_psf(truth, conv, tile=args.tile)
    part_E_noise(truth, conv, psf, tile=args.tile)


if __name__ == "__main__":
    main()
