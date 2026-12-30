"""
compare_ef_all.py

One figure and one table for every ADMM reconstruction of the measured ef
frame, whatever checkpoint produced it, plus l160 and the blurry input.

The problem this solves: each checkpoint has its own dataset_norm, so each ef
patch set is built in a DIFFERENT flux domain and the reconstructions are not
directly comparable in raw values. Every panel is therefore fitted to the l160
reference with a gain AND an offset before display and before the agreement
metrics:

    min_{g,s} || g*recon + s - l160 ||

which makes the comparison one of STRUCTURE, invariant to the arbitrary
photometric calibration each domain carries. The fitted g is reported, because
a g far from 1 is itself informative: it is the scale error the network makes.

`fwd_resid` stays the objective column -- how well each image reproduces the
MEASURED ef frame through the forward operator, computed on the mosaic (never
per patch: a 31px PSF on a 64px patch wraps so badly that l160 itself scores
0.61 against the 0.168 it achieves on the full frame) and with gain and offset
both fitted (the normalized-domain pair carries an offset larger than the
background median, so a gain-only fit is meaningless).

l160 IS NOT A TRUTH. It is a rival deconvolution of the same real data. Every
agreement column is symmetric.

Run:
    python compare_ef_all.py \
        --arm "M32sim F555W=ef_out/v2_f555w:m32_ef_v2_f555w" \
        --arm "Klong=ef_out/v2_klong:m32_ef_v2_klong"
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, "/home/alex/noir_ml/mycode")
from red_pnp_deconvolve import TorchNorm, load_kernel, make_otf  # noqa: E402
import solver_metrics as sm  # noqa: E402

DATA = Path("/home/alex/noir_ml/global/ml-decon/data")
PSF = "/home/alex/noir_ml/mycode/psf_m32_v2_centred.fits"
EDGE = 32


def load_arm(run_dir, data_dir):
    dd = DATA / data_dir
    meta = json.loads((dd / "meta.json").read_text())
    n = json.loads((dd / "norm.json").read_text())
    obs = TorchNorm(n["observed"]).inverse(
        torch.from_numpy(np.load(dd / "val_observed.npy")).double()).numpy()[:, 0]
    ref = TorchNorm(n["ideal"]).inverse(
        torch.from_numpy(np.load(dd / "val_ideal.npy")).double()).numpy()[:, 0]
    rec = np.load(Path(run_dir) / "val_recon.npy")[:, 0]
    return obs, ref, rec, meta


def mosaic(patches, meta):
    y0, y1, x0, x1 = meta["region"]
    out = np.zeros((y1 - y0, x1 - x0))
    P = patches.shape[-1]
    for k, (yy, xx) in enumerate(meta["corners"]):
        out[yy - y0:yy - y0 + P, xx - x0:xx - x0 + P] = patches[k]
    return out


def affine_to(a, target):
    """min_{g,s} ||g*a + s - target||, returning the mapped array and g."""
    A = np.stack([a.ravel(), np.ones(a.size)], 1)
    g, s = np.linalg.lstsq(A, target.ravel(), rcond=None)[0]
    return g * a + s, float(g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True,
                    metavar="LABEL=RUN_DIR:DATA_DIR")
    ap.add_argument("--out", default="ef_out/cmp_all")
    ap.add_argument("--stretch", choices=["asinh", "linear"], default="asinh")
    ap.add_argument("--zoom", default="128:256,128:256")
    ap.add_argument("--sub-background", action="store_true", default=False,
                    help="subtract each panel's own sigma-clipped background "
                         "before display. Needed because the arms produce "
                         "structurally different backgrounds -- the M32sim "
                         "model a flat floor, l160 a textured one -- and no "
                         "affine map can reconcile those, so the least-squares "
                         "fit is set by the bright pixels and the backgrounds "
                         "land at different levels. Subtracting shows SOURCES "
                         "on a common scale, which is the comparison that "
                         "means something.")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    arms = []
    for spec in args.arm:
        lab, _, rest = spec.partition("=")
        run, _, dd = rest.partition(":")
        arms.append((lab, run, dd))

    # the FIRST arm's dataset supplies the common reference frame
    obs0, ref0, _, meta0 = load_arm(arms[0][1], arms[0][2])
    ef_m = mosaic(obs0, meta0)
    ref_m = mosaic(ref0, meta0)
    R, C = ef_m.shape
    Km = make_otf(load_kernel(PSF), (R, C), torch.device("cpu"))
    inner = np.s_[EDGE:R - EDGE, EDGE:C - EDGE]

    def fwd_resid(m):
        t = torch.from_numpy(np.ascontiguousarray(m))[None, None].double()
        Ax = torch.fft.irfft2(Km * torch.fft.rfft2(t), s=(R, C)).numpy()[0, 0]
        a, e = Ax[inner].ravel(), ef_m[inner].ravel()
        g, s = np.linalg.lstsq(np.stack([a, np.ones_like(a)], 1), e, rcond=None)[0]
        return float(np.linalg.norm(g * a + s - e) / np.linalg.norm(e))

    peaks_p = sm.find_peaks(ref0)          # l160's own source list, per patch
    panels = [("ef (input)", ef_m, np.nan), ("l160 (rival)", ref_m, 1.0)]
    rows = []
    for lab, run, dd in arms:
        obs, ref, rec, meta = load_arm(run, dd)
        m, g = affine_to(mosaic(rec, meta), ref_m)
        panels.append((lab, m, g))
        # per-patch metrics against that arm's own correctly-scaled reference
        met = sm.evaluate(rec, ref, peaks_p if ref.shape == ref0.shape else sm.find_peaks(ref))
        met.update(label=lab, fitted_gain=g, fwd=fwd_resid(mosaic(rec, meta)))
        rows.append(met)

    print(f"\n  l160 is a RIVAL DECONVOLUTION, not a truth -- agreement columns "
          f"are symmetric.\n  Only fwd_resid is objective; l160's own value is "
          f"the bar.\n")
    hdr = (f"  {'arm':<22}{'fwd_resid':>11}{'gain→l160':>11}{'conc':>8}"
           f"{'flux/l160':>11}{'phot med':>10}{'phot sct':>10}{'floor%':>8}")
    print(hdr); print("  " + "-" * (len(hdr) - 2))
    print(f"  {'ef (input)':<22}{fwd_resid(ef_m):>11.4f}{'':>11}"
          f"{sm.concentration(obs0, sm.interior_peaks(peaks_p, 64, 64)):>8.3f}")
    print(f"  {'l160 (rival)':<22}{fwd_resid(ref_m):>11.4f}{1.0:>11.3f}"
          f"{sm.concentration(ref0, sm.interior_peaks(peaks_p, 64, 64)):>8.3f}"
          f"{1.0:>11.3f}{1.0:>10.3f}{0.0:>10.3f}"
          f"{100 * float((ref0 <= 0).mean()):>8.2f}")
    for r in rows:
        print(f"  {r['label']:<22}{r['fwd']:>11.4f}{r['fitted_gain']:>11.3f}"
              f"{r['concentration']:>8.3f}{r['flux_ratio']:>11.3f}"
              f"{r['phot_median']:>10.3f}{r['phot_scatter']:>10.3f}"
              f"{r['floor_frac']:>8.2f}")
    json.dump(rows, open(out / "metrics.json", "w"), indent=2, default=float)

    # ---- figures ----
    if args.sub_background:
        from astropy.stats import sigma_clipped_stats
        panels = [(l, m - sigma_clipped_stats(m, sigma=3.0, maxiters=5)[1], g)
                  for l, m, g in panels]
    hi = np.percentile(panels[1][1], 99.8)
    def show(ax, m):
        if args.stretch == "linear":
            ax.imshow(m, cmap="magma", vmin=0, vmax=hi)
        else:
            s = 0.08 * hi
            ax.imshow(np.arcsinh(np.clip(m, 0, None) / s), cmap="magma",
                      vmin=0, vmax=np.arcsinh(hi / s), interpolation="nearest")
    ys, xs = args.zoom.split(",")
    zy = slice(*(int(v) for v in ys.split(":")))
    zx = slice(*(int(v) for v in xs.split(":")))
    for name, sl in (("mosaic", np.s_[:, :]), ("zoom", np.s_[zy, zx])):
        fig, axes = plt.subplots(1, len(panels),
                                 figsize=(3.6 * len(panels), 4.0))
        for ax, (lab, m, g) in zip(np.atleast_1d(axes), panels):
            show(ax, m[sl])
            ax.set_title(lab + ("" if not np.isfinite(g) or g == 1.0
                                else f"\n×{g:.3g} → l160"), fontsize=9, pad=6)
            ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(f"M32 ef frame — ADMM reconstructions vs l160  "
                     f"({args.stretch}, panels affine-fitted to l160"
                     + (", background subtracted" if args.sub_background else "")
                     + ")", fontsize=10, y=0.995)
        fig.tight_layout(rect=[0, 0, 1, 0.90])
        fig.savefig(out / f"{name}.png", dpi=140)
    print(f"\n  wrote {out}/mosaic.png, {out}/zoom.png, {out}/metrics.json")


if __name__ == "__main__":
    main()
