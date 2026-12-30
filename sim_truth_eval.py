#!/usr/bin/env python
"""Score a reconstruction against the m32-sim CATALOGUE truth: flux, position, CMD.

WHY THIS EXISTS.  Every science metric in this project has been measured against
`l160`/`l640` -- another deconvolution of unknown algorithm, not a truth.  That
comparison cannot be adjudicated: the per-object disagreement is symmetric
(nMAD 0.066 mag) and there is no way to say whose scatter it is.  The m32 sim
has an actual catalogue, `stars.dat`: 236,437 sources with exact X, Y, F435W and
F555W.  Against it, flux error and position error are directly measurable and
the optimum is zero.

THE CALIBRATION IS EXACT, NOT FITTED.  `dataset/image_sim.py` renders
`counts = 10^(-0.4(mag - ZP)) * T` with ZP 25.187 / 25.255 VEGAMAG and the
EFFECTIVE exposures T = 45000 / 80000 s -- not the frames' header EXPTIME of
1279, which is one exposure of a mosaic.  Verified to 1.00000 at p10, median and
p90.  So there is no gain to fit and no zero point to register; a flux ratio
here is an absolute statement.

TWO PROPERTIES OF THE GENERATOR THIS SCRIPT MUST RESPECT:

  * The ideal is INTEGER-BINNED (`bin_flux(floor(x), floor(y))`) while the
    observed is placed with a sub-pixel Fourier phase ramp.  So the truth pixel
    for star i is (floor(Y), floor(X)), but the source in the DATA sits at
    (Y-0.5, X-0.5).  They differ by 0.4085 px RMS radially.  Both references are
    reported, because "position error" means different things against each and
    the difference is an irreducible property of the pair.
  * `stars.dat` holds ONE (X,Y) for both bands, so cross-band positions are
    identical and noise-free.  Colour error measured here is therefore a LOWER
    BOUND -- real frames have independent per-band registration.  Flux and
    position error are not affected.

VALIDATION.  Run with `--truth-as-recon` to push the truth render itself through
the identical path.  Completeness should hit the detection ceiling, position
error should be exactly 0 against the integer reference, and flux ratio exactly
1.  Anything else is a bug in this script, not in the solver.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy import ndimage

ML = Path("/home/alex/noir_ml/global/ml-decon")
SIM = ML / "data/m32_sim"
# zeropoint (VEGAMAG, 1 e-/s) and EFFECTIVE exposure, from config/m32_sim.yaml
BAND = {"f435w": dict(zp=25.187, t=45000.0, col="F435W",
                      truth=SIM / "sim_f435w_truth.fits"),
        "f555w": dict(zp=25.255, t=80000.0, col="F555W",
                      truth=SIM / "sim_f555w_truth.fits")}


def decode(z, p):
    """normalized -> physical electrons, for one channel's norm dict."""
    if p.get("method") == "linear":
        return z * (p["hi"] - p["lo"]) + p["lo"]
    s = z * (p["hi_s"] - p["lo_s"]) + p["lo_s"]
    return p["beta"] * np.sinh(s) + p.get("median", 0.0)


def val_corners(data_dir):
    """(index, corner_y, corner_x) for the val split, in manifest order."""
    out = []
    with open(Path(data_dir) / "manifest.csv") as f:
        for r in csv.DictReader(f):
            if r["split"] == "val":
                out.append((int(r["index"]), int(r["corner_y"]),
                            int(r["corner_x"])))
    return out


def detect(img, thresh):
    """threshold -> 3x3 local maxima -> 3x3 box flux. The project's convention."""
    mx = ndimage.maximum_filter(img, size=3)
    peak = (img == mx) & (img > thresh)
    ys, xs = np.nonzero(peak)
    keep = ((ys >= 1) & (ys < img.shape[0] - 1)
            & (xs >= 1) & (xs < img.shape[1] - 1))
    ys, xs = ys[keep], xs[keep]
    flux = np.array([img[y - 1:y + 2, x - 1:x + 2].sum() for y, x in zip(ys, xs)])
    return ys, xs, flux


def nmad(v):
    v = v[np.isfinite(v)]
    return float(1.4826 * np.median(np.abs(v - np.median(v)))) if v.size else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recon", type=Path,
                    help="val_recon.npy; omit with --truth-as-recon")
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--band", required=True, choices=sorted(BAND))
    ap.add_argument("--truth-as-recon", action="store_true",
                    help="VALIDATION: push the truth render through this path")
    ap.add_argument("--nsigma", type=float, default=4.0)
    ap.add_argument("--match-radius", type=float, default=1.5)
    ap.add_argument("--margin", type=int, default=8,
                    help="ignore this many px at each patch edge (PSF wings)")
    ap.add_argument("--max-patches", type=int, default=0)
    ap.add_argument("--recon-domain", default="auto",
                    choices=("auto", "flux", "normalized"),
                    help="the ADMM solver writes PHYSICAL FLUX; auto-detects")
    args = ap.parse_args()

    import json
    B = BAND[args.band]
    norm = json.loads((args.data_dir / "norm.json").read_text())
    corners = val_corners(args.data_dir)

    truth_img = np.asarray(fits.getdata(B["truth"]), np.float64)
    if args.truth_as_recon:
        rec_patches = None
        print(f"[VALIDATION] feeding the truth render through the same path")
    else:
        r = np.load(args.recon)
        rec_patches = (r[:, 0] if r.ndim == 4 else r).astype(np.float64)
        # DOMAIN.  The ADMM solver's x/z/u live in PHYSICAL FLUX (electrons
        # here), because the forward operator is linear only there -- so
        # val_recon.npy must NOT be pushed through the asinh inverse.  Doing so
        # once produced a flux ratio of 1e84: sinh() of already-physical values.
        # The normalized patches live in ~[0,1]; electrons run to ~1e5-1e6, so
        # the two are unmistakable. Auto-detect and say which was used.
        if args.recon_domain == "auto":
            dom = "normalized" if np.nanmax(np.abs(rec_patches)) < 50 else "flux"
        else:
            dom = args.recon_domain
        print(f"[recon] {args.recon}  {rec_patches.shape}  domain={dom} "
              f"(max {np.nanmax(rec_patches):.4g})")
        if dom == "normalized":
            rec_patches = decode(rec_patches, norm["ideal"])
        corners = corners[:len(rec_patches)]
    if args.max_patches:
        corners = corners[:args.max_patches]
    P = truth_img.shape[0] if rec_patches is None else rec_patches.shape[-1]
    if rec_patches is None:
        P = 128

    # ---- catalogue truth -------------------------------------------------
    cat = np.genfromtxt(SIM / "stars.dat", names=True)
    cx, cy = cat["X"], cat["Y"]
    cmag = cat[B["col"]]
    cflux = 10.0 ** (-0.4 * (cmag - B["zp"])) * B["t"]
    print(f"[truth] {len(cx)} catalogue stars, band {args.band}, "
          f"ZP {B['zp']} T {B['t']:g}s")

    # the ideal render integer-bins; the observed is sub-pixel placed
    ix, iy = np.floor(cx).astype(int), np.floor(cy).astype(int)
    sx, sy = cx - 0.5, cy - 0.5          # true sub-pixel position in the data

    tot = dict(nt=0, nd=0, matched=0, spurious=0)
    dx_i, dy_i, dx_s, dy_s, fr, mt, mr = [], [], [], [], [], [], []
    # COMPLETENESS runs the match the OTHER way: for each catalogue star, is
    # there a detection within the radius?  Detection->truth matching gives
    # purity, not completeness, and the two are not interchangeable when the
    # counts differ.  Accumulated as (true magnitude, detected?) per star.
    star_mag, star_found = [], []

    for k, (idx, y0, x0) in enumerate(corners):
        tp = truth_img[y0:y0 + P, x0:x0 + P]
        # rec_patches is already in electrons by this point: either it was
        # written in physical flux by the solver, or it was decoded once above.
        img = tp.copy() if rec_patches is None else rec_patches[k]
        m = args.margin
        # background/threshold from the RECONSTRUCTION's own sky, but the
        # detection depth is set by the truth's threshold -- the project's rule
        bg = np.median(tp); sd = tp[tp <= np.quantile(tp, 0.95)].std()
        thr = bg + args.nsigma * max(sd, 1e-12)
        ys, xs, flux = detect(img, thr)
        sel = (ys >= m) & (ys < P - m) & (xs >= m) & (xs < P - m)
        ys, xs, flux = ys[sel], xs[sel], flux[sel]

        # catalogue stars inside this patch's interior
        inp = ((ix >= x0 + m) & (ix < x0 + P - m)
               & (iy >= y0 + m) & (iy < y0 + P - m))
        tix, tiy = ix[inp] - x0, iy[inp] - y0
        tsx, tsy = sx[inp] - x0, sy[inp] - y0
        tf, tm = cflux[inp], cmag[inp]
        tot["nt"] += int(inp.sum()); tot["nd"] += len(ys)
        if not inp.sum():
            continue
        if not len(ys):
            star_mag.extend(tm.tolist())
            star_found.extend([False] * int(inp.sum()))
            continue

        # ---- completeness: truth -> nearest DETECTION -------------------
        d2c = ((tiy[:, None] - ys[None, :]) ** 2
               + (tix[:, None] - xs[None, :]) ** 2)
        star_mag.extend(tm.tolist())
        star_found.extend((np.sqrt(d2c.min(axis=1))
                           <= args.match_radius).tolist())

        # nearest catalogue star to each detection (against the INTEGER ref,
        # which is what the ideal image actually contains)
        d2 = ((ys[:, None] - tiy[None, :]) ** 2
              + (xs[:, None] - tix[None, :]) ** 2)
        j = np.argmin(d2, axis=1)
        dist = np.sqrt(d2[np.arange(len(ys)), j])
        ok = dist <= args.match_radius
        tot["matched"] += int(ok.sum()); tot["spurious"] += int((~ok).sum())
        dx_i.extend((xs[ok] - tix[j[ok]]).tolist())
        dy_i.extend((ys[ok] - tiy[j[ok]]).tolist())
        dx_s.extend((xs[ok] - tsx[j[ok]]).tolist())
        dy_s.extend((ys[ok] - tsy[j[ok]]).tolist())
        fr.extend((flux[ok] / np.maximum(tf[j[ok]], 1e-12)).tolist())
        mt.extend(tm[j[ok]].tolist())
        mr.extend((B["zp"] - 2.5 * np.log10(
            np.maximum(flux[ok], 1e-12) / B["t"])).tolist())

    dx_i, dy_i = np.array(dx_i), np.array(dy_i)
    dx_s, dy_s = np.array(dx_s), np.array(dy_s)
    fr, mt, mr = np.array(fr), np.array(mt), np.array(mr)
    print(f"\n[patches] {len(corners)}  interior margin {args.margin}px")
    print(f"  catalogue stars in interiors {tot['nt']}   detections {tot['nd']}")
    print(f"  matched detections {tot['matched']}   spurious {tot['spurious']}")
    # NOTE, and this was a mislabel worth keeping flagged: matched/nt is NOT
    # completeness. `matched` counts DETECTIONS that found a star, so it is
    # bounded above by n_detections and collapses when several catalogue stars
    # share one detection -- i.e. it mixes completeness with blending. True
    # completeness is the truth->detection direction, computed below.
    _sf = np.array(star_found, bool)
    print(f"  PURITY {100*tot['matched']/max(tot['nd'],1):6.2f}%"
          f"   (matched detections / all detections)")
    print(f"  COMPLETENESS {100*_sf.mean() if _sf.size else float('nan'):6.2f}%"
          f"   (catalogue stars with a detection within "
          f"{args.match_radius} px)")
    print(f"  detections per catalogue star {tot['nd']/max(tot['nt'],1):.3f}"
          f"   -- below 1 means stars are sharing detections (blending)")

    # ---- COMPLETENESS vs TRUE MAGNITUDE ---------------------------------
    sm, sf = np.array(star_mag), np.array(star_found, bool)
    if sm.size:
        print(f"\nCOMPLETENESS vs TRUE MAGNITUDE  "
              f"(truth -> nearest detection within {args.match_radius} px)")
        print(f"  {'true mag':>14} {'n stars':>9} {'found':>8} "
              f"{'completeness':>13}")
        edges = np.arange(np.floor(sm.min()), np.ceil(sm.max()) + 1, 1.0)
        rows = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            s = (sm >= lo) & (sm < hi)
            if s.sum() < 10:
                continue
            c = float(sf[s].mean())
            rows.append((lo, hi, int(s.sum()), c))
            print(f"  {lo:6.1f}-{hi:5.1f} {int(s.sum()):9d} "
                  f"{int(sf[s].sum()):8d} {100*c:12.2f}%")
        np.savez(Path(args.recon).parent / "sim_truth_completeness.npz"
                 if args.recon else Path("truth_completeness.npz"),
                 mag=sm, found=sf)
        print(f"  (saved per-star mag/found for curve comparison)")

    print(f"\nPOSITION ERROR (matched, px)")
    for nm, dx, dy in (("vs integer-binned ideal", dx_i, dy_i),
                       ("vs true sub-pixel position", dx_s, dy_s)):
        if dx.size:
            rad = np.sqrt(dx ** 2 + dy ** 2)
            print(f"  {nm:28s} dx {np.mean(dx):+.4f}+-{np.std(dx):.4f}  "
                  f"dy {np.mean(dy):+.4f}+-{np.std(dy):.4f}  "
                  f"radial RMS {np.sqrt(np.mean(rad**2)):.4f}")

    print(f"\nFLUX / PHOTOMETRY (3x3 box, absolute -- no gain fitted)")
    if fr.size:
        dm = mr - mt
        print(f"  flux ratio recon/truth  median {np.median(fr):.4f}  "
              f"nMAD {nmad(fr):.4f}")
        print(f"  magnitude error         median {np.median(dm):+.4f}  "
              f"nMAD {nmad(dm):.4f}")
        print(f"\n  {'true mag':>14} {'n':>6} {'flux ratio':>12} {'dmag':>9} "
              f"{'dmag nMAD':>11}")
        edges = np.arange(np.floor(mt.min()), np.ceil(mt.max()) + 1, 1.0)
        for lo, hi in zip(edges[:-1], edges[1:]):
            s = (mt >= lo) & (mt < hi)
            if s.sum() < 10:
                continue
            print(f"  {lo:6.1f}-{hi:5.1f} {int(s.sum()):6d} "
                  f"{np.median(fr[s]):12.4f} {np.median(dm[s]):+9.4f} "
                  f"{nmad(dm[s]):11.4f}")

    if args.truth_as_recon:
        okpos = dx_i.size and np.allclose(dx_i, 0) and np.allclose(dy_i, 0)
        okflux = fr.size and abs(np.median(fr) - 1) < 1e-6
        print(f"\n[VALIDATION] position exactly 0 vs integer ref: {bool(okpos)}")
        print(f"[VALIDATION] flux ratio exactly 1: {bool(okflux)}  "
              f"(median {np.median(fr):.8f})")
        print("  both True => the scoring path is correct; any deviation on a"
              " real reconstruction is the solver's.")


if __name__ == "__main__":
    main()
