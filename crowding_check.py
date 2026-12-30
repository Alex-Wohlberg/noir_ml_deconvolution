#!/usr/bin/env python3
"""
crowding_check.py

The dataset-agnostic version of ef_crowding_check.py: set the MEASURED
photometry of any reconstruction against the crowding error PREDICTED from the
field's own luminosity function, using the mentor's evaluation/crowding_pred
code (Olsen, Blum & Rigaut 2003 confusion noise; completeness law from
Rathore et al. 2025 Eq. 5 as fitted in fit_completeness.py).

Why this is the right reference: the prediction says what photometric error is
ACHIEVABLE at all in a field this dense at a given resolution -- a floor set by
the star counts, not by the algorithm. Scatter sitting at the predicted floor
means the method is confusion-limited and solver tuning will not help; well
above it means there is headroom.

Units: compCrowdError needs `seeing` and sqrt(lumArea) in the SAME length unit;
everything here is PIXELS. The result is in magnitudes and is invariant to the
photometric zeropoint, so instrumental magnitudes are fine.

Run:
    python crowding_check.py \
        --data-dir /path/to/dataset \
        --bench    photom_bench/binned.csv \
        --method   "ADMM+cond" \
        --psf      psf_m32sim_f555w.fits \
        --out-dir  photom_bench/crowding
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/alex/noir_ml/mycode")
sys.path.insert(0, "/home/alex/noir_ml/global/ml-decon/evaluation/crowding_pred")
from red_pnp_deconvolve import TorchNorm, load_kernel, parse_indices  # noqa: E402
from benchmark_eval import detect_and_measure  # noqa: E402
import crowding  # noqa: E402  (the mentor's Olsen+2003 implementation)
from fit_completeness import completeness_model  # noqa: E402

# fitted in fit_completeness.py against the LEFT panel of Olsen+2003 Fig. 14
F0, SIGMA0, SIGMA_S = 0.5, 0.2359, 0.1238


def psf_fwhm_px(path):
    """FWHM in pixels from the azimuthally-summed profile's half-max crossing."""
    k = np.asarray(load_kernel(path), np.float64)
    k = k / k.max()
    c = np.array(k.shape) // 2
    yy, xx = np.mgrid[:k.shape[0], :k.shape[1]]
    r = np.hypot(yy - c[0], xx - c[1]).ravel()
    v = k.ravel()
    order = np.argsort(r)
    r, v = r[order], v[order]
    rb = np.arange(0, r.max(), 0.5)
    prof = np.array([v[(r >= a) & (r < a + 0.5)].mean() if ((r >= a) & (r < a + 0.5)).any()
                     else np.nan for a in rb])
    good = np.isfinite(prof)
    rb, prof = rb[good], prof[good]
    below = np.where(prof < 0.5)[0]
    if not len(below):
        return float("nan")
    i = below[0]
    r_half = np.interp(0.5, [prof[i], prof[i - 1]], [rb[i], rb[i - 1]])
    return 2.0 * r_half


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, required=True,
                   help="dataset directory holding norm.json and {split}_ideal.npy")
    p.add_argument("--split", default="val")
    p.add_argument("--indices", default=None,
                   help="patch subset, e.g. 0:8. Default: all patches in the split")
    p.add_argument("--bench", type=Path, required=True,
                   help="binned.csv written by photometry_benchmark.py")
    p.add_argument("--method", default=None,
                   help="method label to read from the benchmark csv "
                        "(prefix match). Default: the first method in the file")
    p.add_argument("--psf", required=True, help="PSF fits, for the input-resolution curve")
    p.add_argument("--deconv-fwhm", type=float, default=1.5,
                   help="effective FWHM the reconstruction is claimed to deliver")
    p.add_argument("--nsigma", type=float, default=3.0,
                   help="detection threshold for the LF; match the benchmark's")
    p.add_argument("--edge", type=int, default=4)
    p.add_argument("--binsize", type=float, default=0.25, help="LF bin width in mag")
    p.add_argument("--title", default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    a.out_dir.mkdir(parents=True, exist_ok=True)

    # ---- the field's luminosity function, from the TRUTH --------------------
    n = json.loads((a.data_dir / "norm.json").read_text())
    ide = np.load(a.data_dir / f"{a.split}_ideal.npy")
    if a.indices:
        ide = ide[parse_indices(a.indices, len(ide))]
    ide = TorchNorm(n["ideal"]).inverse(
        torch.from_numpy(ide).to(torch.float64)).numpy()[:, 0]
    B, H, W = ide.shape
    flux = []
    for k in range(B):
        _, f = detect_and_measure(ide[k], a.nsigma, a.edge, 3)
        flux.extend(f.tolist())
    flux = np.asarray([f for f in flux if f > 0])
    mag = -2.5 * np.log10(flux)
    area_px2 = B * (H - 2 * a.edge) * (W - 2 * a.edge)
    edges = np.arange(mag.min(), mag.max() + a.binsize, a.binsize)
    counts, _ = np.histogram(mag, bins=edges)
    mag_mid = 0.5 * (edges[:-1] + edges[1:])
    keep = counts > 0
    mag_mid, counts = mag_mid[keep], counts[keep].astype(float)
    print(f"[lf]   {len(flux)} sources from the truth over {area_px2} px^2 "
          f"({len(mag_mid)} bins of {a.binsize} mag)")
    print(f"[lf]   surface density {len(flux) / area_px2 * 1e4:.1f} sources per "
          f"100x100 px  -- instrumental mag {mag.min():.2f}..{mag.max():.2f}")

    fwhm_in = psf_fwhm_px(a.psf)
    print(f"[psf]  {Path(a.psf).name} FWHM = {fwhm_in:.2f} px")

    # ---- predicted crowding error and completeness --------------------------
    preds = {}
    for label, seeing in ((f"input PSF ({fwhm_in:.1f} px FWHM)", fwhm_in),
                          (f"{a.deconv_fwhm:.1f} px FWHM (deconvolved)", a.deconv_fwhm)):
        sig = crowding.compCrowdError(mag_mid, counts, seeing, lumAreaArcsec=area_px2)
        comp = np.clip(completeness_model(sig, F0, SIGMA0, SIGMA_S), 0, 1)
        preds[label] = (sig, comp)

    # ---- measured, from the mentor's photometry benchmark -------------------
    rows = list(csv.DictReader(open(a.bench)))
    label = a.method or rows[0]["method"]
    rows = [r for r in rows if r["method"].startswith(label)]
    if not rows:
        raise SystemExit(f"no rows in {a.bench} with method starting '{label}'")
    m_mid = np.array([float(r["mag_mid"]) for r in rows])
    m_sct = np.array([float(r["phot_scatter_mag"]) for r in rows])
    m_cmp = np.array([float(r["completeness"]) for r in rows]) / 100.0

    hdr = (f"\n{'mag':>6s} {'measured':>9s} {'predicted sigma':>17s} "
           f"{'measured':>9s} {'predicted compl':>17s}\n"
           f"{'':6s} {'scatter':>9s} {'input':>8s} {a.deconv_fwhm:7.1f}px "
           f"{'compl':>9s} {'input':>8s} {a.deconv_fwhm:7.1f}px")
    print(hdr)
    out_rows = []
    for mm, ss, cc in zip(m_mid, m_sct, m_cmp):
        s1 = np.interp(mm, mag_mid, preds[list(preds)[0]][0])
        s2 = np.interp(mm, mag_mid, preds[list(preds)[1]][0])
        c1 = np.interp(mm, mag_mid, preds[list(preds)[0]][1])
        c2 = np.interp(mm, mag_mid, preds[list(preds)[1]][1])
        print(f"{mm:6.2f} {ss:9.3f} {s1:8.3f} {s2:8.3f} "
              f"{cc:9.3f} {c1:8.3f} {c2:8.3f}")
        out_rows.append(dict(mag_mid=mm, measured_scatter=ss,
                             pred_sigma_input=s1, pred_sigma_deconv=s2,
                             measured_compl=cc,
                             pred_compl_input=c1, pred_compl_deconv=c2))
    with open(a.out_dir / "crowding_vs_measured.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)

    # ---- figure -------------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for (lab, (sig, comp)), c in zip(preds.items(), ("#2a78d6", "#008300")):
        ax[0].plot(mag_mid, sig, color=c, lw=1.8, label=f"predicted {lab}")
        ax[1].plot(mag_mid, 100 * comp, color=c, lw=1.8, label=f"predicted {lab}")
    ax[0].plot(m_mid, m_sct, "o-", color="#e87ba4", label=f"measured ({label})")
    ax[1].plot(m_mid, 100 * m_cmp, "o-", color="#e87ba4", label=f"measured ({label})")
    ax[0].set_xlabel("instrumental magnitude  (fainter →)")
    ax[0].set_ylabel(r"photometric error  $\sigma$ (mag)")
    ax[0].set_title("Crowding error: measured vs predicted")
    ax[1].set_xlabel("instrumental magnitude  (fainter →)")
    ax[1].set_ylabel("completeness [%]")
    ax[1].set_title("Completeness: measured vs crowding prediction")
    for x in ax:
        x.grid(color="0.85", lw=0.6)
        x.legend(fontsize=8)
    fig.suptitle(a.title or f"{a.data_dir.name} — Olsen+2003 crowding prediction "
                            f"from the truth luminosity function", fontsize=11)
    fig.tight_layout()
    fig.savefig(a.out_dir / "crowding_vs_measured.png", dpi=140)
    print(f"\nwrote {a.out_dir}/crowding_vs_measured.png")
    print("\nCAVEAT: the LF is built from DETECTED sources, so it is incomplete "
          "at the faint end and the predicted floor there is an underestimate "
          "of the true confusion noise.")


if __name__ == "__main__":
    main()
