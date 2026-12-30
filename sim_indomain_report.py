"""
sim_indomain_report.py

Score and display the IN-DOMAIN control: the M31f11 models run on the val
partition of their own simulation, where a real truth exists.

This is the control for the ef result. On the measured frame the same weights
produced concentration 0.09 against l160's 0.30 and a total flux near zero;
the hypothesis was that the training blur (1.47/1.15 px FWHM) is far narrower
than the ef PSF (3.10 px), so the model never learned to undo a blur that wide.
If that is right, the same model on data whose blur it DOES know should behave
well. That is what this measures.

Caveat on what it proves: this control changes the blur AND the field AND the
noise AND the reference all at once, so a good result here is consistent with
the PSF explanation without isolating it. The clean isolation is to re-blur the
M31f11 truth with the ef PSF and re-run -- same field, same model, only the
blur different.

Run:
    python sim_indomain_report.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/alex/noir_ml/mycode")
from red_pnp_deconvolve import TorchNorm, load_kernel, make_otf, parse_indices  # noqa: E402
import solver_metrics as sm  # noqa: E402
from compare_cond_uncond_m32 import detection_scores  # noqa: E402

BANDS = ("f475w", "f814w")
IDX = "0:64"
OUT = Path("sim_out/report")
NOISE_FLOOR = {"f475w": 0.1609, "f814w": 0.1564}   # ||psf*truth - obs||/||obs||


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data, rows = {}, []
    for b in BANDS:
        D = Path(f"/home/alex/noir_ml/global/ml-decon/data/m31f11_{b}")
        n = json.loads((D / "norm.json").read_text())
        idx = parse_indices(IDX, 10 ** 9)
        obs = TorchNorm(n["observed"]).inverse(
            torch.from_numpy(np.load(D / "val_observed.npy")[idx]).double())
        tru = TorchNorm(n["ideal"]).inverse(
            torch.from_numpy(np.load(D / "val_ideal.npy")[idx]).double())
        rec = np.load(f"sim_out/indomain_{b}/val_recon.npy")[:, 0]
        K = make_otf(load_kernel(f"psf_m31f11_{b}.fits"), (64, 64),
                     torch.device("cpu"))

        def resid(a):
            t = torch.from_numpy(np.ascontiguousarray(a))[:, None].double()
            Ax = torch.fft.irfft2(K * torch.fft.rfft2(t), s=(64, 64))
            return float(torch.linalg.vector_norm(Ax - obs)
                         / torch.linalg.vector_norm(obs))

        tnp = tru.numpy()[:, 0]
        onp = obs.numpy()[:, 0]
        peaks = sm.find_peaks(tnp)
        data[b] = (onp, tnp, rec)
        for name, img in (("observed (input)", onp), ("truth", tnp),
                          ("ADMM reconstruction", rec)):
            m = sm.evaluate(img, tnp, peaks)
            m.update(detection_scores(np.asarray(img, np.float64), tnp))
            m["resid"] = resid(img)
            m["band"], m["name"] = b, name
            rows.append(m)

    hdr = (f"{'band':<7}{'image':<22}{'compl%':>8}{'spur%':>7}{'sig_mag':>8}"
           f"{'conc':>7}{'flux':>7}{'phot med':>9}{'phot sct':>9}"
           f"{'int rmse':>9}{'floor%':>8}{'resid':>8}")
    print(hdr); print("-" * len(hdr))
    for r in rows:
        print(f"{r['band']:<7}{r['name']:<22}{r['completeness']:>8.1f}"
              f"{r['spurious']:>7.1f}{r['sig_mag']:>8.3f}{r['concentration']:>7.3f}"
              f"{r['flux_ratio']:>7.3f}{r['phot_median']:>9.3f}"
              f"{r['phot_scatter']:>9.3f}{r['interior_rmse']:>9.4f}"
              f"{r['floor_frac']:>8.2f}{r['resid']:>8.4f}")
        if r["name"] == "ADMM reconstruction":
            print(f"{'':<7}{'  (noise floor)':<22}{'':>8}{'':>7}{'':>8}{'':>7}"
                  f"{'':>7}{'':>9}{'':>9}{'':>9}{'':>8}"
                  f"{NOISE_FLOOR[r['band']]:>8.4f}")
    json.dump(rows, open(OUT / "metrics.json", "w"), indent=2, default=float)

    # ---- patches: observed / truth / reconstruction, both bands ----
    show = [0, 9, 18, 27, 36, 45]
    fig, axes = plt.subplots(len(show), 6, figsize=(13.5, 2.25 * len(show)),
                             squeeze=False)
    for r, p in enumerate(show):
        for bi, b in enumerate(BANDS):
            onp, tnp, rec = data[b]
            hi = np.percentile(tnp[p], 99.7) or 1.0
            s = 0.08 * hi
            for ci, (lab, img) in enumerate((("observed", onp), ("TRUTH", tnp),
                                             ("ADMM", rec))):
                a = axes[r][bi * 3 + ci]
                a.imshow(np.arcsinh(np.clip(img[p], 0, None) / s), cmap="magma",
                         vmin=0, vmax=np.arcsinh(hi / s))
                a.set_xticks([]); a.set_yticks([])
                if r == 0:
                    a.set_title(f"{b.upper()}  {lab}", fontsize=9)
        axes[r][0].set_ylabel(f"val patch {p}", fontsize=8)
    fig.suptitle("M31f11 IN-DOMAIN control — ADMM on the val partition of the "
                 "simulation it was trained on (asinh, per-patch scale from the truth)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "patches.png", dpi=140)
    print(f"\nwrote {OUT}/patches.png and {OUT}/metrics.json")


if __name__ == "__main__":
    main()
