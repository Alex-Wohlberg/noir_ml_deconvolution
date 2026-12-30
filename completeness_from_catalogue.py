#!/usr/bin/env python3
"""
completeness_from_catalogue.py

Predicted completeness vs magnitude for a field, from NOTHING BUT A STAR
CATALOGUE.

WHY THIS EXISTS. `fit_completeness.py` in the mentor's crowding_pred folder is
a ONE-TIME CALIBRATION: it fits the Rathore et al. (2025) Eq. 5 tanh law

    f(sigma) = f0 * (1 - tanh((sigma - sigma0) / sigma_s))

to points digitized from the LEFT panel of Olsen, Blum & Rigaut (2003) Fig. 14,
and its answer is the three constants below. That fit does not depend on your
data, so it is done once and reused. The digitized input file
(`olsen_fig14_left.txt`) was never shipped with the repo, which makes
`fit_completeness.py` unrunnable -- but that blocks only RE-deriving the
constants, never applying them.

So the runtime chain needs only the catalogue:

    catalogue -> luminosity function -> compCrowdError (Olsen+2003)
              -> sigma_crowd(mag) -> tanh law -> completeness(mag)

UNITS. crowding.compCrowdError only requires that `seeing` and sqrt(lumArea)
carry the SAME length unit, and it is invariant to the photometric zeropoint.
Everything here is in PIXELS: the seeing is a FWHM in px and the area is a
pixel count, so no arcsec/pixel-scale conversion is needed or wanted.

Accepts either catalogue layout:
  * `X Y <band> [<band> ...]` with a real header, e.g. data/m32_sim/stars.dat
    (`X Y F435W F555W`) -- pick the column with --band
  * the `X Y I J H K mass` layout lumfunc.py/crowding_lf.py read

Run:
    python completeness_from_catalogue.py \
        /home/alex/noir_ml/global/ml-decon/data/m32_sim/stars.dat \
        --band F555W --fwhm 3.49 --plot compl.png
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CP = Path("/home/alex/noir_ml/global/ml-decon/evaluation/crowding_pred")
sys.path.insert(0, str(CP))
import crowding                                    # noqa: E402
from fit_completeness import completeness_model    # noqa: E402

# The output of fit_completeness.py against Olsen+2003 Fig. 14 (left panel).
# f0 is held at 0.5 so completeness saturates at exactly 1.
F0, SIGMA0, SIGMA_S = 0.5, 0.2359, 0.1238


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("catalogue", help="star list; needs X, Y and a magnitude column")
    p.add_argument("--band", default=None,
                   help="magnitude column name (default: the last numeric column)")
    p.add_argument("--fwhm", type=float, action="append", required=True,
                   metavar="PX", help="beam FWHM in PIXELS; repeat for several "
                                      "beams (e.g. --fwhm 3.49 --fwhm 1.5)")
    p.add_argument("--binsize", type=float, default=0.5)
    p.add_argument("--area-px", type=float, default=None,
                   help="field area in px^2 (default: the catalogue's X/Y "
                        "bounding box)")
    p.add_argument("--range", nargs=2, type=float, metavar=("MIN", "MAX"),
                   default=None)
    p.add_argument("--out", default=None, help="write the table here")
    p.add_argument("--plot", default=None)
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)

    d = pd.read_csv(a.catalogue, sep=r"\s+")
    cols = list(d.columns)
    if "X" not in cols or "Y" not in cols:
        sys.exit(f"need X and Y columns; {a.catalogue} has {cols}")
    band = a.band or [c for c in cols if c not in ("X", "Y", "mass")][-1]
    if band not in cols:
        sys.exit(f"--band {band} not in {cols}")
    x, y, m = d["X"].to_numpy(float), d["Y"].to_numpy(float), d[band].to_numpy(float)
    good = np.isfinite(m)
    x, y, m = x[good], y[good], m[good]

    # Bounding box of the star positions, in px^2. Pass --area-px when the
    # catalogue is a deduped/trimmed subset whose span understates the true
    # footprint -- the predicted sigma goes as 1/sqrt(area).
    area_px = a.area_px if a.area_px else (x.max() - x.min()) * (y.max() - y.min())

    lo, hi = a.range if a.range else (np.floor(m.min()), np.ceil(m.max()))
    edges = np.arange(lo, hi + a.binsize, a.binsize)
    centers = 0.5 * (edges[:-1] + edges[1:])
    counts, _ = np.histogram(m, bins=edges)

    print(f"[cat]  {len(m)} stars from {Path(a.catalogue).name}, band {band}, "
          f"mag {m.min():.2f}..{m.max():.2f}")
    print(f"[area] {area_px:.0f} px^2  ->  {len(m)/area_px*1e4:.1f} stars per "
          f"100x100 px")
    print(f"[law]  f0={F0} sigma0={SIGMA0} sigma_s={SIGMA_S}  "
          f"(fit_completeness.py's cached output; not re-fit here)")

    res = {}
    for fw in a.fwhm:
        sig = crowding.compCrowdError(centers, counts.astype(float), fw,
                                      lumAreaArcsec=float(area_px))
        res[fw] = (sig, np.clip(completeness_model(sig, F0, SIGMA0, SIGMA_S), 0, 1))

    hdr = f"{'mag':>8s} {'N':>7s}" + "".join(
        f" | {'sig@'+str(fw)+'px':>11s} {'compl%':>7s}" for fw in a.fwhm)
    print("\n" + hdr)
    lines = []
    for i, c in enumerate(centers):
        if counts[i] == 0:
            continue
        row = f"{c:8.2f} {counts[i]:7d}"
        for fw in a.fwhm:
            row += f" | {res[fw][0][i]:11.4f} {100*res[fw][1][i]:7.1f}"
        print(row)
        lines.append([c, counts[i]] + [v for fw in a.fwhm
                                       for v in (res[fw][0][i], res[fw][1][i])])

    print("\nCAVEAT: compCrowdError integrates the LF from the faint end, so the "
          "last bins are\nunderestimates -- the integral truncates at the "
          "catalogue's own faint limit.")

    if a.out:
        head = ("mag_center count " +
                " ".join(f"sigma_{fw}px completeness_{fw}px" for fw in a.fwhm))
        np.savetxt(a.out, np.array(lines), header=head, fmt="%12.6g")
        print(f"wrote {a.out}")

    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        k = counts > 0
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        for fw in a.fwhm:
            sig, comp = res[fw]
            ax[0].plot(centers[k], sig[k], lw=1.8, label=f"{fw} px beam")
            ax[1].plot(centers[k], 100 * comp[k], lw=1.8, label=f"{fw} px beam")
        ax[0].set_ylabel(r"predicted crowding error $\sigma$ (mag)")
        ax[1].set_ylabel("predicted completeness [%]")
        ax[1].set_ylim(0, 105)
        for b in ax:
            b.set_xlabel(f"{band}  (fainter →)")
            b.grid(color="0.85", lw=0.6)
            b.legend(fontsize=8)
        fig.suptitle(f"Olsen+2003 crowding prediction from {Path(a.catalogue).name} "
                     f"({len(m)} stars, {area_px:.0f} px²)", fontsize=10)
        fig.tight_layout()
        fig.savefig(a.plot, dpi=140)
        print(f"wrote {a.plot}")


if __name__ == "__main__":
    main()
