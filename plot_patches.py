"""
plot_patches.py

Write compare.png for any run directory that already holds a
{split}_recon.npy, without re-running the solver. Works on the DPS dirs, the
ADMM sweep dirs and the L1 dirs alike, so every method's figure gets the same
stretch and the panels can actually be compared across methods.

The stretch is dps_cond_m32.panel_norm -- per panel, asinh, with a guard for
the m32 truths' exactly-zero background. Do NOT switch this to
shared_norm(truth): on this data sig_std(truth) is 0.0 and the stretch
collapses into a black/white step function that shows only which pixels are
nonzero. That artifact already produced one wrong conclusion.

    python plot_patches.py dps_m32/*/ sweep_admm/ds4_eta1 l1_m32/*/
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from red_pnp_deconvolve import (TorchNorm, AsinhNorm, load_kernel, make_otf,
                                parse_indices, show, sig_std, row_norm)
from dps_cond_m32 import panel_norm

DATA = "/home/alex/noir_ml/global/ml-decon/data/m32_klong_nosky"
PSF = "psf_klong_epsf.fits"
IDX = "94,282,470,658,846,1034,1222,1410"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--data-dir", default=DATA)
    ap.add_argument("--psf-file", default=PSF)
    ap.add_argument("--indices", default=IDX)
    ap.add_argument("--split", default="val")
    ap.add_argument("--gain", type=float, default=1.0)
    ap.add_argument("--n-show", type=int, default=4,
                   help="patches per figure; 0 = all of them")
    ap.add_argument("--name", default="compare.png")
    ap.add_argument("--combined", type=Path, default=None, metavar="PNG",
                   help="instead of one figure per run, write ONE figure with "
                        "a row per patch and a column per run "
                        "(observed | truth | each run). This is the only view "
                        "that lets methods be compared on the same patch.")
    ap.add_argument("--per-panel", action="store_true", default=False,
                   help="combined mode: give each panel its own stretch "
                        "instead of one per row. Makes reconstructions look "
                        "noisier than the truth for a display reason -- see "
                        "row_norm's docstring.")
    args = ap.parse_args()

    D = Path(args.data_dir)
    n = json.loads((D / "norm.json").read_text())
    idx = parse_indices(args.indices, 10 ** 9)
    b = TorchNorm(n["observed"]).inverse(
        torch.from_numpy(np.load(D / f"{args.split}_observed.npy")[idx]).double()
    ).numpy()[:, 0]
    truth = TorchNorm(n["ideal"]).inverse(
        torch.from_numpy(np.load(D / f"{args.split}_ideal.npy")[idx]).double()
    ).numpy()[:, 0]
    H, W = b.shape[-2:]
    K = make_otf(load_kernel(args.psf_file), (H, W), torch.device("cpu")).numpy()

    if args.combined:
        loaded = []
        for d in args.dirs:
            f = d / f"{args.split}_recon.npy"
            if not f.exists():
                print(f"[skip] {d}: no {args.split}_recon.npy")
                continue
            x = np.load(f)
            # label with the parent too: a bare "ds4_eta1" does not say which
            # SOLVER produced it, and these grids mix three of them.
            lbl = f"{d.parent.name}/{d.name}" if d.parent.name not in ("", ".") \
                else d.name
            loaded.append((lbl, x[:, 0] if x.ndim == 4 else x))
        if not loaded:
            raise SystemExit("nothing to plot")
        ns = b.shape[0] if args.n_show <= 0 else min(args.n_show, b.shape[0])
        ncol = 2 + len(loaded)
        fig, axes = plt.subplots(ns, ncol, figsize=(2.9 * ncol, 3.0 * ns),
                                 squeeze=False)
        for i in range(ns):
            # one width per row (see row_norm); the observed is excluded from
            # the scale because it is blurred and sits at a different peak.
            nrm = (None if args.per_panel
                   else row_norm([truth[i]] + [x[i] for _, x in loaded]))
            show(axes[i][0], b[i], "observed" if i == 0 else "", panel_norm(b[i]))
            axes[i][0].set_ylabel(f"idx {idx[i]}", fontsize=9)
            axes[i][0].axis("on")
            axes[i][0].set_xticks([]); axes[i][0].set_yticks([])
            show(axes[i][1], truth[i], "truth" if i == 0 else "",
                 nrm or panel_norm(truth[i]))
            for j, (name, x) in enumerate(loaded):
                show(axes[i][2 + j], x[i], name if i == 0 else "",
                     nrm or panel_norm(x[i]))
        fig.tight_layout()
        args.combined.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.combined, dpi=140)
        plt.close(fig)
        print(f"[fig] {args.combined}  ({ns} patches x {ncol} columns)")
        return

    for d in args.dirs:
        f = d / f"{args.split}_recon.npy"
        if not f.exists():
            print(f"[skip] {d}: no {args.split}_recon.npy")
            continue
        x = np.load(f)
        x = x[:, 0] if x.ndim == 4 else x
        ns = min(args.n_show, x.shape[0])
        fig, axes = plt.subplots(ns, 4, figsize=(13, 3.2 * ns), squeeze=False)
        for i in range(ns):
            show(axes[i][0], b[i], f"observed (idx {idx[i]})", panel_norm(b[i]))
            show(axes[i][1], x[i], f"{d.name} recon", panel_norm(x[i]))
            show(axes[i][2], truth[i], "truth", panel_norm(truth[i]))
            r = args.gain * np.fft.irfft2(np.fft.rfft2(x[i]) * K, s=(H, W)) - b[i]
            v = max(float(np.percentile(np.abs(r), 99.5)), 1e-30)
            axes[i][3].imshow(r, origin="lower", cmap="RdBu_r", vmin=-v, vmax=v)
            axes[i][3].set_title("A(x) - b", fontsize=9)
            axes[i][3].axis("off")
        fig.tight_layout()
        fig.savefig(d / args.name, dpi=140)
        plt.close(fig)
        print(f"[fig] {d / args.name}")


if __name__ == "__main__":
    main()
