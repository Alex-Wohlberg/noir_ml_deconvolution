#!/usr/bin/env python3
"""
fit_zp_lf_match.py

Fit the instrumental -> calibrated zeropoint for m31bK50 by matching our own
luminosity function onto the m31b.out catalogue's.

WHY THIS IS THE ONLY AVAILABLE CALIBRATION. m31b.out does NOT register to
m31bK50.fits -- tested four ways (scale, axis swap, both flips, and a crop
offset by FFT cross-correlation; the best offset scored 0.0189 against a
2nd-best of 0.0174, i.e. flat). The two are most likely different REALISATIONS
of the same simulation: same luminosity function and density, different star
placement. So there is no star-by-star match to calibrate against, and the LF
itself is the only shared quantity.

THE FIT IS ON SURFACE DENSITY, NOT SHAPE. Both sides are converted to N per
deg^2 using the SAME apix that crowding_lf.py used (recovered from the header's
area and the catalogue's own pixel span), so the normalisation is not free --
only the shift is. That is what makes the residual rms meaningful.

BRIGHT BINS ONLY. Our LF turns over where our detection becomes incomplete,
the catalogue's where the simulation stops. Fitting across either turnover
would drag the shift. --fit-range selects the calibrated-magnitude window where
both are complete.

Run:
    python fit_zp_lf_match.py --band K
    python fit_zp_lf_match.py --band K --indices 0:256 --fit-range 19 22
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/alex/noir_ml/mycode")
from red_pnp_deconvolve import TorchNorm, parse_indices          # noqa: E402
from benchmark_eval import detect_and_measure                    # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = "/home/alex/noir_ml/global/ml-decon/data/m31bK50"
CAT = "/home/alex/noir_ml/mycode/m31b.out"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--band", default="K")
    p.add_argument("--crowd", default="m31b_crowd/m31b_{band}_crowd.txt")
    p.add_argument("--indices", default="0:256")
    p.add_argument("--nsigma", type=float, default=3.0)
    p.add_argument("--edge", type=int, default=4)
    p.add_argument("--binsize", type=float, default=0.25)
    p.add_argument("--fit-range", nargs=2, type=float, default=None,
                   help="calibrated-magnitude window to fit over. Default: the "
                        "bins between the catalogue's faintest populated bin "
                        "and OUR LF peak, both of which are turnovers")
    p.add_argument("--out", default="m31b_crowd/zp_fit_{band}.png")
    return p.parse_args(argv)


def our_lf(a):
    """Instrumental magnitudes of the TRUTH-image detections, and the area."""
    n = __import__("json").loads(open(DATA + "/norm.json").read())
    ide = np.load(DATA + "/val_ideal.npy")
    idx = parse_indices(a.indices, len(ide))
    tru = TorchNorm(n["ideal"]).inverse(
        torch.from_numpy(ide[idx]).to(torch.float64)).numpy()[:, 0]

    fluxes = []
    for k in range(len(tru)):
        _, f = detect_and_measure(tru[k], a.nsigma, a.edge, 3)
        fluxes.append(f)
    flux = np.concatenate([f for f in fluxes if len(f)])
    flux = flux[flux > 0]
    # interior only -- the detector excludes `edge` px on every side
    side = tru.shape[-1] - 2 * a.edge
    area_px2 = len(tru) * side * side
    return -2.5 * np.log10(flux), area_px2


def main(argv=None):
    a = parse_args(argv)
    crowd = Path(a.crowd.format(band=a.band))

    # ---- the catalogue side, and the apix crowding_lf.py used ---------------
    hdr = [l for l in open(crowd) if l.startswith("#")]
    area_deg2 = float([h for h in hdr if "area=" in h][0]
                      .split("area=")[1].split("deg")[0].strip())
    cat = np.loadtxt(CAT, usecols=(0, 1), skiprows=1)
    span_x = cat[:, 0].max() - cat[:, 0].min()
    span_y = cat[:, 1].max() - cat[:, 1].min()
    apix = np.sqrt(area_deg2 * 3600.0 ** 2 / (span_x * span_y))
    print(f"catalogue span {span_x:.1f} x {span_y:.1f} px, area {area_deg2:.4e} deg^2"
          f"  -> apix {apix:.6f} arcsec/px")

    cmag, ccnt, cdens, _ = np.loadtxt(crowd, unpack=True)[:4]

    # ---- our side ----------------------------------------------------------
    imag, area_px2 = our_lf(a)
    our_area_deg2 = area_px2 * apix ** 2 / 3600.0 ** 2
    print(f"ours: {len(imag)} sources over {area_px2} px^2 = {our_area_deg2:.4e} deg^2"
          f"  ({our_area_deg2 / area_deg2 * 100:.2f}% of the catalogue footprint)")

    # bin ours on the SAME grid, offset by a trial zeropoint
    half = a.binsize / 2.0
    edges = np.concatenate([cmag - half, [cmag[-1] + half]])

    def our_dens(zp):
        c, _ = np.histogram(imag + zp, bins=edges)
        return c / our_area_deg2, c

    # ---- fit ---------------------------------------------------------------
    # Coarse scan then refine: the objective is not convex (two LFs with
    # turnovers can lock onto the wrong branch), so scan the whole plausible
    # range rather than trusting a local minimiser.
    if a.fit_range is None:
        lo = cmag[ccnt > 0].min()
        hi = None                       # set per-trial from OUR peak
    else:
        lo, hi = a.fit_range

    def resid(zp):
        d, c = our_dens(zp)
        if a.fit_range is None:
            peak = np.argmax(d)
            k = (cmag >= lo) & (np.arange(len(cmag)) <= peak)
        else:
            k = (cmag >= lo) & (cmag <= hi)
        k = k & (ccnt > 0) & (c > 0)
        if k.sum() < 3:
            return np.inf, k
        r = np.log10(d[k]) - np.log10(cdens[k])
        return float(np.sqrt((r ** 2).mean())), k

    grid = np.arange(20.0, 30.0, 0.01)
    scores = np.array([resid(z)[0] for z in grid])
    zp = float(grid[np.argmin(scores)])
    rms, k = resid(zp)
    d, c = our_dens(zp)
    print(f"\nZP = {zp:.2f}   rms {rms:.3f} dex over {k.sum()} bins "
          f"({cmag[k].min():.2f} .. {cmag[k].max():.2f} calibrated)")
    print(f"  our sources in the fit window: {c[k].sum()}")

    # curvature of the objective -> how well determined the shift is
    near = np.abs(grid - zp) < 1.0
    within = grid[near][scores[near] < rms * 1.1]
    print(f"  ZP range within 10% of the best rms: "
          f"{within.min():.2f} .. {within.max():.2f}")

    # ---- figure ------------------------------------------------------------
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    ax.semilogy(cmag[ccnt > 0], cdens[ccnt > 0], "-", color="#2ca02c", lw=1.8,
                label=f"m31b.out {a.band}")
    ax.semilogy(cmag[c > 0], d[c > 0], "o-", color="#e6194b", ms=4, lw=1.6,
                label=f"ours, instrumental + {zp:.2f}")
    ax.axvspan(cmag[k].min() - half, cmag[k].max() + half, color="0.85", zorder=0,
               label="fit window")
    ax.set_xlabel(f"{a.band} (calibrated)")
    ax.set_ylabel("N per deg$^2$ per bin")
    ax.legend(fontsize=9)
    ax.grid(color="0.9", lw=0.6)
    ax.set_title(f"LF match: ZP = {zp:.2f}, rms {rms:.3f} dex")

    ax2.plot(grid, scores, "-", color="#1f77b4", lw=1.5)
    ax2.axvline(zp, color="#e6194b", lw=1.2)
    ax2.set_xlabel("trial zeropoint")
    ax2.set_ylabel("rms residual (dex)")
    ax2.set_ylim(0, min(2.0, float(np.nanmax(scores[np.isfinite(scores)]))))
    ax2.grid(color="0.9", lw=0.6)
    ax2.set_title("objective (scanned, not locally minimised)")

    fig.tight_layout()
    out = a.out.format(band=a.band)
    fig.savefig(out, dpi=140)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
