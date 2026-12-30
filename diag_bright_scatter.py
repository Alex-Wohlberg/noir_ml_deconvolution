#!/usr/bin/env python3
"""
diag_bright_scatter.py

Why is the photometric scatter of the BRIGHT sources worse than the crowding
floor, when the mid-range sources sit 3x below it?

Measured on 256 m31bK50 val patches, C_wide: the scatter FLATTENS at 0.03-0.06
mag toward the bright end while the predicted confusion floor keeps falling, so
brightward of K~21.5 we are solver-limited. This script asks WHICH mechanism,
by testing four candidates against each other on the same matched sources:

  aperture   is the flux simply outside the 3x3 box? (the halo puts power at
             r=2-5 px). Re-measure the SAME matched pairs at box 3/5/7/9. If
             the bright-end scatter collapses with a wider box it is an
             aperture-and-halo effect, i.e. a measurement choice, not a solver
             defect.
  blending   is it a neighbour? Correlate |dmag| against the distance to the
             nearest truth source and that neighbour's flux ratio.
  clamp      is it the asinh top of range? The z-update clamps x0 to [0,1] in
             NORMALIZED units and x = beta*sinh(zA) is explosive there. Report
             where each source's truth peak sits in z, and split dmag by it.
  edge       is it the 31x31 PSF against a 64x64 patch? Correlate against the
             distance to the patch border.

OUTLIERS ARE THE POINT. In the brightest bin std=0.060 against MAD=0.036 and a
bias of only 0.020, so a tail is dragging the std rather than every bright star
being slightly wrong. The tail is reported separately from the core.

Run:
    python diag_bright_scatter.py
    python diag_bright_scatter.py --recon admm_m31bK50_C_wide_256/val_recon.npy \
        --indices 0:256 --bright-mag -1.0
"""
import argparse
import json
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/alex/noir_ml/mycode")
from red_pnp_deconvolve import TorchNorm, parse_indices          # noqa: E402
from benchmark_eval import (detect_and_measure, sky_stats,       # noqa: E402
                            match_catalogues)

DATA = "/home/alex/noir_ml/global/ml-decon/data/m31bK50"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--recon", default="admm_m31bK50_C_wide_256/val_recon.npy")
    p.add_argument("--indices", default="0:256")
    p.add_argument("--nsigma", type=float, default=3.0)
    p.add_argument("--edge", type=int, default=4)
    p.add_argument("--match-radius", type=float, default=1.0)
    p.add_argument("--boxes", nargs="+", type=int, default=[3, 5, 7, 9])
    p.add_argument("--bright-mag", type=float, default=-1.0,
                   help="instrumental magnitude brighter than which a source "
                        "counts as BRIGHT (default -1.0 ~ the top two bins of "
                        "the 0.1-99.9 percentile benchmark)")
    return p.parse_args(argv)


def boxflux(img, x, y, b, sky):
    """detect_and_measure's step-4 flux at an ARBITRARY box size.

    Two things must match benchmark_eval exactly or the numbers are not
    comparable to the benchmark's:
      * positions are (x, y), so x indexes the COLUMN;
      * the flux is sky-subtracted, sub.sum() - sky * sub.size. Skipping this
        is not a small effect -- the truth sits on a floor 7.18% of which is
        exact zero while the reconstruction's sky is near zero, so an
        unsubtracted box carries a brightness-independent offset that lands
        entirely in the faint end and leaks into the scatter everywhere.
    Detection stays at box 3 so the POSITIONS are held fixed and only the
    aperture changes; maximum_filter(size=box) would otherwise merge peaks and
    conflate deblending with aperture.
    """
    r = b // 2
    y0, y1 = max(0, y - r), min(img.shape[0], y + r + 1)
    x0, x1 = max(0, x - r), min(img.shape[1], x + r + 1)
    sub = img[y0:y1, x0:x1]
    return float(sub.sum() - sky * sub.size)


def main(argv=None):
    a = parse_args(argv)
    n = json.loads(open(DATA + "/norm.json").read())
    ide = np.load(DATA + "/val_ideal.npy")
    idx = parse_indices(a.indices, len(ide))
    tn = TorchNorm(n["ideal"])
    tru = tn.inverse(torch.from_numpy(ide[idx]).to(torch.float64)).numpy()[:, 0]
    rec = np.load(a.recon)
    rec = rec[:, 0] if rec.ndim == 4 else rec
    assert len(rec) == len(tru), f"{len(rec)} recon vs {len(tru)} truth patches"

    S = tru.shape[-1]
    recs = {b: [] for b in a.boxes}
    trus = {b: [] for b in a.boxes}
    nn_d, nn_ratio, edge_d, zpeak, tflux = [], [], [], [], []

    for k in range(len(tru)):
        ip, ifx = detect_and_measure(tru[k], a.nsigma, a.edge, 3)
        sky_t, sig_t = sky_stats(tru[k])
        thr = sky_t + a.nsigma * sig_t
        sky_i, sig_i = sky_stats(rec[k])
        ns = (thr - sky_i) / max(sig_i, 1e-30)
        mp, mfx = detect_and_measure(rec[k], ns, a.edge, 3)
        if not len(ifx) or not len(mp):
            continue
        for i, j in match_catalogues(ip, ifx, mp, mfx, a.match_radius):
            tx, ty = int(ip[i, 0]), int(ip[i, 1])
            rx, ry = int(mp[j, 0]), int(mp[j, 1])
            for b in a.boxes:
                trus[b].append(boxflux(tru[k], tx, ty, b, sky_t))
                recs[b].append(boxflux(rec[k], rx, ry, b, sky_i))
            tflux.append(float(ifx[i]))
            # nearest OTHER truth source, and how bright it is relative
            d = np.hypot(ip[:, 0] - ip[i, 0], ip[:, 1] - ip[i, 1])
            d[i] = np.inf
            m = int(np.argmin(d))
            nn_d.append(float(d[m]))
            nn_ratio.append(float(ifx[m] / max(ifx[i], 1e-30)))
            edge_d.append(float(min(ty, tx, S - 1 - ty, S - 1 - tx)))
            # where the truth PEAK sits in NORMALIZED z (the clamp is at 1.0)
            zpeak.append(float(tn.forward(
                torch.tensor([[[[tru[k][ty, tx]]]]], dtype=torch.float64)).item()))

    for d in (recs, trus):
        for b in d:
            d[b] = np.asarray(d[b])
    nn_d = np.asarray(nn_d); nn_ratio = np.asarray(nn_ratio)
    edge_d = np.asarray(edge_d); zpeak = np.asarray(zpeak)
    tmag = -2.5 * np.log10(np.asarray(tflux))

    def dmag(b):
        r, t = recs[b], trus[b]
        out = np.full(len(r), np.nan)
        ok = (r > 0) & (t > 0)
        out[ok] = -2.5 * np.log10(r[ok] / t[ok])
        return out

    B = tmag < a.bright_mag
    print(f"{len(tmag)} matched pairs, {B.sum()} brighter than "
          f"instrumental {a.bright_mag:+.1f}\n")

    # ---- 1. aperture -------------------------------------------------------
    print("APERTURE  -- same matched pairs, re-measured at each box size")
    print(f"  {'box':>4s}{'bright std':>12s}{'bright MAD':>12s}{'bright bias':>13s}"
          f"{'faint std':>11s}{'faint MAD':>11s}")
    for b in a.boxes:
        d = dmag(b)
        gb = B & np.isfinite(d); gf = (~B) & np.isfinite(d)
        mad = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))
        print(f"  {b:4d}{np.std(d[gb]):12.4f}{mad(d[gb]):12.4f}"
              f"{np.median(d[gb]):13.4f}{np.std(d[gf]):11.4f}{mad(d[gf]):11.4f}")

    d3 = dmag(3)
    g = B & np.isfinite(d3)
    core = np.abs(d3 - np.median(d3[g])) < 3 * 1.4826 * np.median(
        np.abs(d3[g] - np.median(d3[g])))

    # ---- 2. the tail -------------------------------------------------------
    out = g & ~core
    print(f"\nTAIL  -- bright sources beyond 3x MAD at box 3")
    print(f"  {out.sum()} of {g.sum()} ({100 * out.sum() / max(g.sum(), 1):.1f}%)"
          f"   std with tail {np.std(d3[g]):.4f}  ->  without {np.std(d3[g & core]):.4f}")
    if out.sum():
        print(f"  tail dmag range {d3[out].min():+.3f} .. {d3[out].max():+.3f}, "
              f"median {np.median(d3[out]):+.3f}")
        print(f"  tail median nn-dist {np.median(nn_d[out]):.2f} px  vs core "
              f"{np.median(nn_d[g & core]):.2f} px")

    # ---- 3-5. what |dmag| correlates with ----------------------------------
    print("\nMECHANISM  -- Spearman rho of |dmag| (box 3) against each candidate, "
          "bright sources only")
    from scipy.stats import spearmanr
    for name, v in (("nn distance (blend)", nn_d[g]),
                    ("nn flux ratio", nn_ratio[g]),
                    ("edge distance", edge_d[g]),
                    ("truth peak in z (clamp)", zpeak[g]),
                    ("truth magnitude", tmag[g])):
        rho, p = spearmanr(v, np.abs(d3[g]))
        print(f"  {name:26s} rho {rho:+.3f}   p {p:.1e}")

    # ---- 6. split by the clamp --------------------------------------------
    print(f"\nCLAMP  -- the z-update clamps x0 to [0,1]; truth peaks in z:")
    qs = np.percentile(zpeak[g], [50, 90, 99, 100])
    print(f"  bright sources: median {qs[0]:.3f}  p90 {qs[1]:.3f}  "
          f"p99 {qs[2]:.3f}  max {qs[3]:.3f}")
    print(f"  fraction of ALL matched with truth peak z > 1.0 (clamped): "
          f"{100 * (zpeak > 1.0).mean():.2f}%   of bright: "
          f"{100 * (zpeak[g] > 1.0).mean():.2f}%")
    for lo, hi in ((0.0, 0.8), (0.8, 0.9), (0.9, 1.0), (1.0, 9.9)):
        m = g & (zpeak >= lo) & (zpeak < hi)
        if m.sum() >= 5:
            print(f"    z {lo:.1f}-{hi:.1f}: n={m.sum():5d}  std {np.std(d3[m]):.4f}"
                  f"  bias {np.median(d3[m]):+.4f}")

    # ---- 7. split by blending ---------------------------------------------
    print(f"\nBLEND  -- bright sources split by distance to the nearest truth source")
    for lo, hi in ((0, 2), (2, 3), (3, 5), (5, 99)):
        m = g & (nn_d >= lo) & (nn_d < hi)
        if m.sum() >= 5:
            print(f"    nn {lo}-{hi} px: n={m.sum():5d}  std {np.std(d3[m]):.4f}"
                  f"  MAD {1.4826 * np.median(np.abs(d3[m] - np.median(d3[m]))):.4f}"
                  f"  bias {np.median(d3[m]):+.4f}")


if __name__ == "__main__":
    main()


def tail_forensics(argv=None):
    """Second pass: WHAT are the 8% of bright sources in the tail?

    The first pass rules out aperture, blending and the x0 clamp, and shows the
    core sits at the crowding floor -- so the excess IS the tail. Candidates
    tested here:
      patch       do outliers cluster in particular patches? That would point
                  at a per-patch effect (brightness anchor, local sky) rather
                  than a per-source one.
      centroid    is the recon's peak 1 px off? Matching allows 1.0 px, and a
                  shifted centroid moves flux out of a 3x3 box.
      rank        are they simply the brightest sources in the field?
      sign        symmetric (noise-like) or one-sided (a bias on a subset)?
    """
    pass
