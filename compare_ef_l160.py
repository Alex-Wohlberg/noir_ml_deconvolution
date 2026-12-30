"""
compare_ef_l160.py

Score a BLIND deconvolution of m32b_phase_v2ef.fits against m32b_phase_v2l160.fits
and mosaic the patches back into the 512x512 region they were cut from.

l160 IS NOT A TRUTH. It is a rival deconvolution of the same real data, so
every "agreement" number below is symmetric -- it says the two reconstructions
differ, not which one is right. The one asymmetric, objective column is
`fwd_resid`: how well each image reproduces the MEASURED ef frame through the
forward operator, with a per-image gain fitted so an arbitrary flux calibration
cannot flatter either. l160 sets the bar there, and it is a bar with a known
value (0.168 over the full frame).

Run:
    python compare_ef_l160.py --runs ef_out/sparse ef_out/l160like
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

DD = Path("/home/alex/noir_ml/global/ml-decon/data/m32_ef_l160_matched")


def mosaic(patches, corners, y0, x0, y1, x1):
    out = np.zeros((y1 - y0, x1 - x0), dtype=np.float64)
    P = patches.shape[-1]
    for k, (yy, xx) in enumerate(corners):
        out[yy - y0:yy - y0 + P, xx - x0:xx - x0 + P] = patches[k]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--data-dir", default=str(DD),
                    help="default is the MATCHED pair (the constant folded into "
                         "the reference), which is the only one where "
                         "ef = psf*ideal holds exactly and flux ratios mean "
                         "anything")
    ap.add_argument("--out", default="ef_out/compare")
    ap.add_argument("--stretch", choices=["asinh", "linear"], default="asinh",
                    help="display transfer function. 'linear' is the honest "
                        "photometric view -- flux is proportional to what you "
                        "see -- but it shows only the top of the range, "
                        "because in this data the sources are 100x the "
                        "background. asinh compresses that so the background "
                        "texture is visible at all. Neither is more correct; "
                        "they answer different questions.")
    ap.add_argument("--vmax-pct", type=float, default=99.8,
                    help="percentile of the l160 mosaic mapped to white")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    globals()['DD'] = Path(args.data_dir)
    DT = torch.float64

    meta = json.loads((DD / "meta.json").read_text())
    y0, y1, x0, x1 = meta["region"]
    corners = [tuple(c) for c in meta["corners"]]
    n = json.loads((DD / "norm.json").read_text())
    obs_n, ide_n = TorchNorm(n["observed"]), TorchNorm(n["ideal"])
    b = obs_n.inverse(torch.from_numpy(np.load(DD / "val_observed.npy")).to(DT))
    ref = ide_n.inverse(torch.from_numpy(np.load(DD / "val_ideal.npy")).to(DT))
    B, _, H, W = b.shape
    K = make_otf(load_kernel(meta["psf"]), (H, W), torch.device("cpu"))

    print(f"[data] {B} patches from ef [{y0}:{y1},{x0}:{x1}], "
          f"psf {Path(meta['psf']).name}")
    print(f"[pair] ef = {meta['ef_to_l160']['gain']:.3f} * (psf * l160) + "
          f"{meta['ef_to_l160']['sky']:.3f}, full-frame pixel residual "
          f"{meta['ef_to_l160']['pixel_residual']:.4f}")
    print("[warn] l160 is a RIVAL DECONVOLUTION, not a truth. Agreement "
          "columns are symmetric; only fwd_resid is objective.\n")

    # The forward residual MUST be computed on the mosaic, not per patch. A
    # 31 px PSF on a 64 px patch with periodic FFT boundaries wraps so badly
    # that l160 itself scores 0.62 patchwise against the 0.168 it achieves on
    # the full frame -- the number would be measuring the patch geometry, not
    # the reconstruction. On the 512 px mosaic (border cropped) it measures
    # what it is supposed to.
    ef_m = mosaic(b.numpy()[:, 0], corners, y0, x0, y1, x1)
    Rm, Cm = ef_m.shape
    Km = make_otf(load_kernel(meta["psf"]), (Rm, Cm), torch.device("cpu"))
    EDGE = 32

    def fwd_resid(arr):
        """min_{g,s} ||g*(A x) + s - ef|| / ||ef||, mosaic, border cropped.

        BOTH constants are fitted, not just the gain. In this normalized
        domain the ef<->l160 relation carries an offset of -0.0101, which is
        larger in magnitude than ef's own background median (0.0029): fitting
        only a gain leaves that offset in the residual and reports 0.61 for
        l160 against the 0.168 it actually achieves. Fitting both makes the
        column measure STRUCTURE, which is the only thing comparable between
        two reconstructions on different flux calibrations.
        """
        m = mosaic(arr, corners, y0, x0, y1, x1)
        t = torch.from_numpy(np.ascontiguousarray(m))[None, None].to(DT)
        Ax = torch.fft.irfft2(Km * torch.fft.rfft2(t), s=(Rm, Cm)).numpy()[0, 0]
        i = np.s_[EDGE:Rm - EDGE, EDGE:Cm - EDGE]
        a, e = Ax[i].ravel(), ef_m[i].ravel()
        g, s = np.linalg.lstsq(np.stack([a, np.ones_like(a)], 1), e,
                               rcond=None)[0]
        return float(np.linalg.norm(g * a + s - e) / np.linalg.norm(e)), float(g)

    ref_np = ref.numpy()[:, 0]
    peaks = sm.find_peaks(ref_np)                 # l160's own source list
    rows = [("ef (input, blurry)", b.numpy()[:, 0]),
            ("l160 (rival deconv)", ref_np)]
    for spec in args.runs:
        d, _, label = spec.partition("=")
        d = Path(d)
        rows.append((label or f"ADMM+cond [{d.name}]",
                     np.load(d / "val_recon.npy")[:, 0]))

    print(f"{'':28s} {'fwd_resid':>10s} {'gain':>8s} {'conc':>7s} "
          f"{'flux/l160':>10s} {'phot med':>9s} {'phot sct':>9s} "
          f"{'rmse/l160':>10s} {'floor%':>7s}")
    res = {}
    for name, img in rows:
        m = sm.evaluate(img, ref_np, peaks)
        fr, g = fwd_resid(img)
        res[name] = dict(m, fwd_resid=fr, fitted_gain=g)
        print(f"{name:28s} {fr:10.4f} {g:8.3f} {m['concentration']:7.3f} "
              f"{m['flux_ratio']:10.3f} {m['phot_median']:9.3f} "
              f"{m['phot_scatter']:9.3f} {m['interior_rmse']:10.4f} "
              f"{m['floor_frac']:7.2f}")
    print(f"\n  fwd_resid: how well each image reproduces the MEASURED ef "
          f"frame. l160's is the bar.")
    (out / "metrics.json").write_text(json.dumps(res, indent=2, default=float))

    # ---- mosaic ----
    fig, axes = plt.subplots(1, len(rows), figsize=(4.2 * len(rows), 4.6))
    ref_m = mosaic(ref_np, corners, y0, x0, y1, x1)
    hi = np.percentile(ref_m, args.vmax_pct)

    def show(ax, m):
        if args.stretch == "linear":
            ax.imshow(m, cmap="magma", vmin=0, vmax=hi)
        else:
            s = 0.08 * hi
            ax.imshow(np.arcsinh(np.clip(m, 0, None) / s), cmap="magma",
                      vmin=0, vmax=np.arcsinh(hi / s))

    for ax, (name, img) in zip(np.atleast_1d(axes), rows):
        m = mosaic(img, corners, y0, x0, y1, x1)
        show(ax, m)
        ax.set_title(name, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"M32 ef frame [{y0}:{y1},{x0}:{x1}] — blind ADMM "
                 f"deconvolution vs the l160 reconstruction "
                 f"({args.stretch}, common scale, vmax = p{args.vmax_pct} of l160)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "mosaic.png", dpi=140)

    # ---- zoom on one 128px corner, where the source-level difference shows --
    fig2, axes2 = plt.subplots(1, len(rows), figsize=(4.2 * len(rows), 4.6))
    sl = np.s_[128:256, 128:256]
    for ax, (name, img) in zip(np.atleast_1d(axes2), rows):
        m = mosaic(img, corners, y0, x0, y1, x1)[sl]
        show(ax, m)
        ax.set_title(name, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    fig2.suptitle(f"128x128 detail ({args.stretch})", fontsize=11)
    fig2.tight_layout()
    fig2.savefig(out / "zoom.png", dpi=140)
    print(f"wrote {out}/mosaic.png, {out}/zoom.png, {out}/metrics.json")


if __name__ == "__main__":
    main()
