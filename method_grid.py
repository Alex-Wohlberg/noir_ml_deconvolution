"""
method_grid.py

One figure with every reconstruction method side by side, each column labelled
with its pooled-catalogue scores, so the visual and the numbers sit together.

Pulls the already-computed reconstructions from disk rather than re-running
anything:
    final_out/sampler_variants.npz   observed, sampler eta=1/0, RED-sharp
    admm_tune_out/recon_it200_ns4.npy  tuned ADMM-diffusion
    l1_out/l1_best.npz                 FISTA-L1, ADMM-L1

ON THE "TRUTH COMPLETENESS = 88.3%" THAT LOOKS WRONG
----------------------------------------------------
It is not a bug and it is not a property of any reconstruction. The truth
CATALOGUE is defined by detecting the truth image at --truth-nsigma 2.0
(2000 sources); every reconstruction, including the truth itself, is then
detected at --nsigma 5.0 (1766 sources on the truth). 1766/2000 = 88.3%.
The 234 "missed" sources lie between 2 and 5 sigma -- undetectable at the
detection threshold even from a perfect image. Feed the truth in with
--nsigma 2.0 and it scores 100%. So 88.3% is the correct CEILING for the
metric as configured, and completeness should be read against it, not
against 100%.

Usage:  python method_grid.py [--patches 5] [--nsigma 5.0]
"""

import argparse
import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import solver_metrics as SM
from admm_tune import catalogue_score, Det
from red_pnp_deconvolve import show

sys.path.insert(0, "/home/alex/noir_ml/global/ml-decon/evaluation")
import completeness_analysis as CA


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--patches", type=int, default=5)
    p.add_argument("--nsigma", type=float, default=5.0)
    p.add_argument("--truth-nsigma", type=float, default=2.0)
    p.add_argument("--out", type=Path, default=Path("method_grid.png"))
    args = p.parse_args()

    Det.nsigma = args.nsigma
    Det.truth_nsigma = args.truth_nsigma

    sv = np.load("final_out/sampler_variants.npz")
    l1 = np.load("l1_out/l1_best.npz")
    admm = np.load("admm_tune_out/recon_it200_ns4.npy")
    truth = l1["truth"]
    H, W = truth.shape[-2:]
    ipk = SM.interior_peaks(SM.find_peaks(truth), H, W)

    methods = [
        ("observed",          sv["observed"]),
        ("FISTA-L1",          l1["fista_0.006"]),
        ("ADMM-L1",           l1["admml1_rho0.1"]),
        ("RED-sharp",         sv["RED_sharp"]),
        ("ADMM-diffusion",    admm),
        ("sampler eta=1",     sv["sampler"]),
        ("sampler eta=0",     sv["samp_eta0"]),
        ("TRUTH",             truth),
    ]

    print(f"[detect] truth catalogue at {args.truth_nsigma} sigma, "
          f"reconstructions at {args.nsigma} sigma")
    scores = {}
    for nm, img in methods:
        s = catalogue_score(img, truth)
        s["conc"] = SM.concentration(img, ipk)
        scores[nm] = s
        print(f"  {nm:<18} compl {s['compl']:5.1f}%  spur {s['spur']:5.1f}%  "
              f"flux {s['flux']:.3f}  <10% {s['w10']:4.1f}%  conc {s['conc']:.3f}")

    n = min(args.patches, truth.shape[0])
    ncol = len(methods)
    fig, ax = plt.subplots(n, ncol, figsize=(2.75 * ncol, 3.15 * n + 1.0),
                           squeeze=False)
    for c, (nm, img) in enumerate(methods):
        s = scores[nm]
        head = (f"{nm}\ncompl {s['compl']:.1f}%   spur {s['spur']:.1f}%\n"
                f"flux {s['flux']:.3f}   conc {s['conc']:.3f}")
        for r in range(n):
            show(ax[r, c], img[r], "")
        ax[0, c].set_title(head, fontsize=9,
                           color=("black" if nm != "TRUTH" else "darkgreen"))
    for r in range(n):
        ax[r, 0].set_ylabel(f"patch {r}", fontsize=9)

    fig.suptitle(
        f"Reconstruction methods, m31bK50 val, psf_50_true  |  "
        f"pooled catalogue: 2000 truth sources @ {args.truth_nsigma}sigma, "
        f"detection @ {args.nsigma}sigma  |  "
        f"completeness ceiling = {scores['TRUTH']['compl']:.1f}% "
        f"(the truth's own score, NOT 100%)",
        fontsize=11, y=0.997)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    fig.savefig(args.out, dpi=125)
    plt.close(fig)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
