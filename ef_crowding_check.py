"""
ef_crowding_check.py

Set the MEASURED photometry of the ef reconstruction against the crowding
error PREDICTED from the field's own luminosity function, using the mentor's
evaluation/crowding_pred code (Olsen, Blum & Rigaut 2003, Eq. for confusion
noise; completeness law from Rathore et al. 2025 Eq. 5 as fitted in
fit_completeness.py).

Why this is the right reference. Comparing to l160 only says the two
reconstructions differ. The crowding prediction says what photometric error is
ACHIEVABLE at all in a field this dense at a given resolution -- a floor set by
the star counts, not by the algorithm. If the measured scatter sits at the
predicted floor, the method is confusion-limited and no amount of solver
tuning helps; if it sits well above, there is headroom.

Units. compCrowdError needs `seeing` and sqrt(lumArea) in the SAME length
unit; it does not care which. Everything here is in PIXELS, so `seeing` is the
PSF FWHM in px and `lumAreaArcsec` is the detection area in px^2. The result is
still in magnitudes, and it is invariant to the photometric zeropoint: scaling
every flux by k multiplies both sqrt(integral) and lumVector by k, which
cancels -- so instrumental magnitudes are fine.

Two resolutions are predicted, because that is the whole point of deconvolving:
  * the ef PSF's own FWHM -- the confusion floor a classical measurement on the
    input image would face;
  * a 1.5 px effective FWHM -- roughly what the reconstructions deliver.

Run:
    python ef_crowding_check.py
"""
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
from red_pnp_deconvolve import TorchNorm, load_kernel  # noqa: E402
from benchmark_eval import detect_and_measure  # noqa: E402
import crowding  # noqa: E402  (the mentor's Olsen+2003 implementation)
from fit_completeness import completeness_model  # noqa: E402

# fitted in fit_completeness.py against the LEFT panel of Olsen+2003 Fig. 14
F0, SIGMA0, SIGMA_S = 0.5, 0.2359, 0.1238

DD = Path("/home/alex/noir_ml/global/ml-decon/data/m32_ef_l160_matched")
BENCH = Path("/home/alex/noir_ml/mycode/ef_out/photom_bench_matched/binned.csv")
PSF = "/home/alex/noir_ml/mycode/psf_m32_epsf.fits"
EDGE, NSIGMA, BINSIZE = 4, 3.0, 0.25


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
    # smooth radial profile: mean value in 0.5 px annuli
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


def main():
    # ---- the field's luminosity function, from the l160 reference ----------
    n = json.loads((DD / "norm.json").read_text())
    ide = TorchNorm(n["ideal"]).inverse(
        torch.from_numpy(np.load(DD / "val_ideal.npy")).to(torch.float64)).numpy()[:, 0]
    B, H, W = ide.shape
    flux = []
    for k in range(B):
        _, f = detect_and_measure(ide[k], NSIGMA, EDGE, 3)
        flux.extend(f.tolist())
    flux = np.asarray([f for f in flux if f > 0])
    mag = -2.5 * np.log10(flux)
    area_px2 = B * (H - 2 * EDGE) * (W - 2 * EDGE)
    edges = np.arange(mag.min(), mag.max() + BINSIZE, BINSIZE)
    counts, _ = np.histogram(mag, bins=edges)
    mag_mid = 0.5 * (edges[:-1] + edges[1:])
    keep = counts > 0
    mag_mid, counts = mag_mid[keep], counts[keep].astype(float)
    print(f"[lf]   {len(flux)} sources from the l160 reference over "
          f"{area_px2} px^2 ({len(mag_mid)} bins of {BINSIZE} mag)")
    print(f"[lf]   surface density {len(flux) / area_px2 * 1e4:.1f} sources per "
          f"100x100 px  -- instrumental mag {mag.min():.2f}..{mag.max():.2f}")

    fwhm_in = psf_fwhm_px(PSF)
    print(f"[psf]  ef PSF FWHM = {fwhm_in:.2f} px")

    # ---- predicted crowding error and completeness -------------------------
    preds = {}
    for label, seeing in ((f"at the ef PSF ({fwhm_in:.1f} px FWHM)", fwhm_in),
                          ("at 1.5 px FWHM (deconvolved)", 1.5)):
        sig = crowding.compCrowdError(mag_mid, counts, seeing,
                                      lumAreaArcsec=area_px2)
        comp = np.clip(completeness_model(sig, F0, SIGMA0, SIGMA_S), 0, 1)
        preds[label] = (sig, comp)

    # ---- measured, from the mentor's photometry benchmark ------------------
    rows = [r for r in csv.DictReader(open(BENCH))
            if r["method"].startswith("ADMM+cond (sky const)")]
    m_mid = np.array([float(r["mag_mid"]) for r in rows])
    m_sct = np.array([float(r["phot_scatter_mag"]) for r in rows])
    m_cmp = np.array([float(r["completeness"]) for r in rows]) / 100.0

    print(f"\n{'mag':>6s} {'measured':>9s} {'predicted sigma':>17s} "
          f"{'measured':>9s} {'predicted compl':>17s}")
    print(f"{'':6s} {'scatter':>9s} {'ef PSF':>8s} {'1.5px':>8s} "
          f"{'compl':>9s} {'ef PSF':>8s} {'1.5px':>8s}")
    for mm, ss, cc in zip(m_mid, m_sct, m_cmp):
        s1 = np.interp(mm, mag_mid, preds[list(preds)[0]][0])
        s2 = np.interp(mm, mag_mid, preds[list(preds)[1]][0])
        c1 = np.interp(mm, mag_mid, preds[list(preds)[0]][1])
        c2 = np.interp(mm, mag_mid, preds[list(preds)[1]][1])
        print(f"{mm:6.2f} {ss:9.3f} {s1:8.3f} {s2:8.3f} "
              f"{cc:9.3f} {c1:8.3f} {c2:8.3f}")

    # ---- figure ----
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for (label, (sig, comp)), c in zip(preds.items(), ("#2a78d6", "#008300")):
        ax[0].plot(mag_mid, sig, color=c, lw=1.8, label=f"predicted {label}")
        ax[1].plot(mag_mid, 100 * comp, color=c, lw=1.8,
                   label=f"predicted {label}")
    ax[0].plot(m_mid, m_sct, "o-", color="#e87ba4", label="measured (ADMM+cond)")
    ax[1].plot(m_mid, 100 * m_cmp, "o-", color="#e87ba4",
               label="measured (ADMM+cond)")
    ax[0].set_xlabel("instrumental magnitude  (fainter →)")
    ax[0].set_ylabel(r"photometric error  $\sigma$ (mag)")
    ax[0].set_title("Crowding error: measured vs predicted")
    ax[1].set_xlabel("instrumental magnitude  (fainter →)")
    ax[1].set_ylabel("completeness [%]")
    ax[1].set_title("Completeness: measured vs crowding prediction")
    for a in ax:
        a.grid(color="0.85", lw=0.6); a.legend(fontsize=8)
    fig.suptitle("M32 ef field — Olsen+2003 crowding prediction from the l160 "
                 "luminosity function", fontsize=11)
    fig.tight_layout()
    out = Path("ef_out/crowding"); out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "crowding_vs_measured.png", dpi=140)
    print(f"\nwrote {out}/crowding_vs_measured.png")
    print("\nCAVEAT: the LF is built from l160's DETECTED sources, so it is "
          "incomplete at the faint end and the predicted floor there is an "
          "underestimate of the true confusion noise.")


if __name__ == "__main__":
    main()
