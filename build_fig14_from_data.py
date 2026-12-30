#!/usr/bin/env python3
"""
build_fig14_from_data.py

Build the two-column (crowding_error, completeness) file that
`fit_completeness.py` reads -- from OUR OWN data instead of digitized points
off Olsen, Blum & Rigaut (2003) Fig. 14.

HOW. For every magnitude bin of the m32 simulation:
  * sigma  = crowding.compCrowdError on the TRUE luminosity function
             (data/m32_sim/stars.dat) at the arm's beam FWHM
  * f      = measured completeness: detect on the arm's image, match to the
             input catalogue within 1 px, divide by the number of catalogue
             stars in that bin
Pairing them per bin gives exactly the (sigma, f) points Fig. 14 plots.

WHICH ARM. Default is `observed` -- the seeing-limited frame -- because that is
what the filled circles of Olsen's left panel are, and because its beam is a
known 3.49 px. A reconstruction can be used with --arm recon, but its effective
beam is not a single well-defined number, so --fwhm must then be supplied by
hand and the result is a description of that solver, not of seeing.

TWO THINGS THIS CANNOT DO
-------------------------
1. IT DOES NOT LET YOU CLAIM AGREEMENT WITH THE PREDICTION. Once the law is
   fitted to our own measured completeness, using it to "predict" our
   completeness is circular. The value of the Olsen constants in this project
   is that they are EXTERNAL. Fit your own to COMPARE against theirs, never to
   replace them in the comparison plots.
2. OUR COMPLETENESS IS NOT PURELY CROWDING-LIMITED. The observed frame has
   photon+read noise, so faint-end completeness falls for reasons Olsen's
   crowding-only relation does not model. Expect our sigma0 to come out LOW
   (completeness dying sooner than crowding alone explains). That gap is the
   noise contribution and is the main reason to read this as a diagnostic
   rather than a recalibration.

Run:
    python build_fig14_from_data.py --out fig14_from_m32sim.txt
    python fit_completeness.py fig14_from_m32sim.txt --plot fit.png
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ML = Path("/home/alex/noir_ml/global/ml-decon")
CP = ML / "evaluation/crowding_pred"
sys.path.insert(0, "/home/alex/noir_ml/mycode")
sys.path.insert(0, str(CP))
from red_pnp_deconvolve import TorchNorm                              # noqa: E402
from benchmark_eval import detect_and_measure, match_catalogues       # noqa: E402
import crowding                                                       # noqa: E402

PY = "/opt/conda/miniconda3/envs/py313/bin/python"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=str(ML / "data/m32_sim_f555w"))
    p.add_argument("--catalogue", default=str(ML / "data/m32_sim/stars.dat"))
    p.add_argument("--band", default="F555W")
    p.add_argument("--arm", default="observed", choices=["observed", "truth", "recon"])
    p.add_argument("--recon", default=None, help="val_recon.npy, for --arm recon")
    p.add_argument("--fwhm", type=float, default=3.49,
                   help="beam FWHM in px for the sigma prediction (default: the "
                        "m32sim f555w observed beam, 3.49)")
    p.add_argument("--binsize", type=float, default=0.5)
    p.add_argument("--nsigma", type=float, default=3.0)
    p.add_argument("--edge", type=int, default=4)
    p.add_argument("--min-per-bin", type=int, default=20,
                   help="drop bins with fewer catalogue stars than this; small "
                        "bins are pure shot noise and drag the fit")
    p.add_argument("--out", default="fig14_from_data.txt")
    p.add_argument("--max-patches", type=int, default=None,
                   help="use only the first N val patches. REQUIRED when "
                        "comparing an --arm recon fit against an --arm observed "
                        "fit: sigma depends on the LF and the footprint area, "
                        "so arms covering different patch counts are not on the "
                        "same sigma axis")
    p.add_argument("--from-truth-image", action="store_true", default=False,
                   help="build the reference list by DETECTING on the ideal "
                        "image instead of reading a star catalogue. Required "
                        "for m31bK50, whose m31b.out does not register to the "
                        "frame. Read the note in main() before comparing the "
                        "fitted constants against an m32 build")
    p.add_argument("--no-rising-only", dest="rising_only", action="store_false",
                   default=True,
                   help="keep the falling branch of sigma too. It makes "
                        "sigma(mag) two-valued and the tanh fit degrades "
                        "badly; only useful to demonstrate that")
    p.add_argument("--fit", action="store_true",
                   help="also invoke fit_completeness.py on the result")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    dd = Path(a.data_dir)
    n = json.loads((dd / "norm.json").read_text())

    if a.arm == "recon":
        if not a.recon:
            sys.exit("--arm recon needs --recon path/to/val_recon.npy")
        img = np.load(a.recon)
        img = img[:, 0] if img.ndim == 4 else img
        B = img.shape[0]
    else:
        key = "observed" if a.arm == "observed" else "ideal"
        raw = np.load(dd / f"val_{key}.npy")
        B = len(raw) if a.max_patches is None else min(a.max_patches, len(raw))
        raw = raw[:B]
        img = TorchNorm(n[key]).inverse(
            torch.from_numpy(raw).to(torch.float64)).numpy()[:, 0]
    P = img.shape[-1]

    rows = [r for r in csv.DictReader(open(dd / "manifest.csv"))
            if r["split"] == "val"][:B]
    corners = [(int(r["corner_y"]), int(r["corner_x"])) for r in rows]

    if a.from_truth_image:
        # NO POSITIONAL TRUTH CATALOGUE AVAILABLE (m31bK50: m31b.out does NOT
        # register to m31bK50.fits -- measured, the brightest 3000 entries land
        # on a >99th-percentile pixel 8.9% of the time against a 9.2% random
        # baseline, under scaling, swapping and both flips). So the reference
        # list is built by detecting on the IDEAL image, exactly as
        # photometry_benchmark.py builds its input catalogue.
        #
        # What this changes: completeness is then measured against what is
        # DETECTABLE in the truth, not against a true input list. Sources too
        # blended to find even in the truth are excluded from the denominator,
        # so completeness runs HIGH at fixed sigma relative to the m32 build and
        # the fitted sigma0 is biased UP. The two fields are not interchangeable.
        ide = TorchNorm(n["ideal"]).inverse(
            torch.from_numpy(np.load(dd / "val_ideal.npy")[:B]).to(torch.float64)
        ).numpy()[:, 0]
        local = {k: [] for k in range(B)}
        seen_g, mags_u, gid = {}, [], 0
        for k, (cy, cx) in enumerate(corners):
            pos, flx = detect_and_measure(ide[k], a.nsigma, a.edge, 3)
            for (px, py), f in zip(pos, flx):
                if f <= 0:
                    continue
                key = (round(py + cy), round(px + cx))     # dedupe the overlap
                if key not in seen_g:
                    seen_g[key] = gid
                    mags_u.append(-2.5 * np.log10(f))
                    gid += 1
                local[k].append((px, py, -2.5 * np.log10(f), seen_g[key]))
        Min = np.array(mags_u)
    else:
        cat = np.loadtxt(a.catalogue, skiprows=1)
        CX, CY = np.floor(cat[:, 0]).astype(int), np.floor(cat[:, 1]).astype(int)
        CM = cat[:, 2 if a.band == "F435W" else 3]

        # Catalogue stars inside the trimmed patch interiors, carrying the
        # global index so the stride-32 overlap cannot count one star twice.
        keep = np.zeros(len(cat), bool)
        local = {k: [] for k in range(B)}
        for k, (cy, cx) in enumerate(corners):
            m = ((CY >= cy + a.edge) & (CY < cy + P - a.edge) &
                 (CX >= cx + a.edge) & (CX < cx + P - a.edge))
            keep |= m
            for i in np.where(m)[0]:
                local[k].append((CX[i] - cx, CY[i] - cy, CM[i], int(i)))
        Min = CM[keep]

    # Union footprint, in px^2: compCrowdError needs seeing and sqrt(area) in
    # the same unit, and both are pixels here.
    cov = set()
    for cy, cx in corners:
        for y in range(cy + a.edge, cy + P - a.edge):
            for x in range(cx + a.edge, cx + P - a.edge):
                cov.add((y, x))
    area_px = float(len(cov))

    # ---- measured completeness per magnitude bin -------------------------
    matched_mags, seen = [], set()
    for k in range(B):
        pos, flx = detect_and_measure(img[k], a.nsigma, a.edge, 3)
        rk = local[k]
        if not rk or not len(pos):
            continue
        ip = np.array([[x, y] for (x, y, _, _) in rk], float)
        im = np.array([m for (_, _, m, _) in rk])
        gi = [g for (_, _, _, g) in rk]
        mp = np.array(pos, float).reshape(-1, 2)
        mf = np.array(flx, float)
        for i, j in match_catalogues(ip, 10 ** (-0.4 * im), mp, mf, radius=1.0):
            if gi[i] not in seen:
                seen.add(gi[i])
                matched_mags.append(im[i])
    matched_mags = np.array(matched_mags)

    edges = np.arange(np.floor(Min.min()), np.ceil(Min.max()) + a.binsize, a.binsize)
    centers = 0.5 * (edges[:-1] + edges[1:])
    n_in, _ = np.histogram(Min, bins=edges)
    n_rec, _ = np.histogram(matched_mags, bins=edges)

    sigma = crowding.compCrowdError(centers, n_in.astype(float), a.fwhm,
                                    lumAreaArcsec=area_px)

    ok = n_in >= a.min_per_bin
    f = np.zeros_like(centers)
    f[ok] = n_rec[ok] / n_in[ok]

    # RISING BRANCH ONLY. compCrowdError integrates the LF from the faint end,
    # so once past the LF peak there are few sources left to add confusion and
    # the predicted sigma falls again. That makes sigma(mag) two-valued: the
    # faintest bin here has sigma 0.059 at completeness 0.02, while a bright bin
    # has sigma 0.054 at completeness 1.00. No monotone law can fit both, and
    # including the turnover drags the fit badly (RMS 0.228 -> 0.061 measured).
    # Keep only bins up to the sigma maximum.
    if a.rising_only and ok.any():
        peak = int(np.argmax(np.where(ok, sigma, -np.inf)))
        drop = ok & (np.arange(len(centers)) > peak)
        if drop.any():
            print(f"[cut]  sigma peaks at mag {centers[peak]:.2f} "
                  f"({sigma[peak]:.4f}); dropping {int(drop.sum())} fainter bins "
                  f"on the falling branch (LF truncation artifact)")
        ok = ok & (np.arange(len(centers)) <= peak)

    print(f"[arm]  {a.arm}  beam {a.fwhm} px   {B} patches of {P}x{P}")
    print(f"[cat]  {len(Min)} catalogue stars in {area_px:.0f} px^2 "
          f"({len(Min)/area_px*1e4:.1f} per 100x100 px)")
    print(f"[det]  {len(matched_mags)} matched -> overall completeness "
          f"{100*len(matched_mags)/len(Min):.1f}%\n")
    print(f"{'mag':>7s} {'N_in':>6s} {'N_rec':>6s} {'sigma':>8s} {'compl':>7s}")
    out = []
    for i, c in enumerate(centers):
        if not ok[i]:
            continue
        print(f"{c:7.2f} {n_in[i]:6d} {n_rec[i]:6d} {sigma[i]:8.4f} {f[i]:7.3f}")
        out.append((sigma[i], f[i]))

    out = np.array(out)
    # fit_completeness.py sorts nothing; give it ascending sigma for a clean plot
    out = out[np.argsort(out[:, 0])]
    np.savetxt(a.out, out, fmt="%12.6f",
               header=f"crowding_error  completeness\n"
                      f"built by build_fig14_from_data.py from "
                      f"{Path(a.catalogue).name}, arm={a.arm}, fwhm={a.fwhm}px\n"
                      f"NOT digitized from Olsen+2003 -- see the module docstring")
    print(f"\nwrote {a.out}  ({len(out)} points)")

    if a.fit:
        print("\n[fit_completeness.py]")
        # NOTE: fit_completeness.py takes the file as --datafile (it was a
        # positional argument until 2026-09-08).
        r = subprocess.run([PY, str(CP / "fit_completeness.py"),
                            "--datafile", str(Path(a.out).resolve())],
                           capture_output=True, text=True, cwd=CP)
        print("  " + "\n  ".join(r.stdout.strip().splitlines()))
        if r.returncode:
            print("  ! " + r.stderr.strip()[-300:])
        print("\n  Olsen+2003 reference:  sigma0 = 0.2359   sigma_s = 0.1238")


if __name__ == "__main__":
    main()
