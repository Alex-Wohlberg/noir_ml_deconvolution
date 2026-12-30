"""
cmd_patch_panels.py

Image-level companion to `cmd_two_band.py`: one patch, both bands, three
columns (observed / ours / reference). This is the figure that explains the
CMD differences, because the two reconstructions fail in visibly different
ways and those failure modes are what set each catalogue's spurious rate.

What it shows, and why it matters for the CMD:

  observed   blurred and confusion-limited -- sources ~6 px apart under a
             ~2-3 px PSF, so neighbours merge.
  ours       isolated SINGLE-PIXEL spikes on a near-flat background. That is
             by construction: the prior was trained on m32-sim truths that are
             literally one pixel per star (~95% exact zeros, no sub-pixel
             spreading, no diffuse component), so that is what it emits on
             real data. The output is a CATALOGUE, not an image.
  reference  sources sitting on a labyrinth of ~2 px worms -- Richardson-Lucy
             speckle, amplified noise rather than structure.

Neither background is evidence of sources. They matter for the CMD because
the matched-filter depth cut treats them differently: ours are many very FAINT
fabricated spikes, which the cut removes (it drops ~75% of our detections);
the reference's speckle peaks carry enough amplitude to survive (it drops ~5%
of the reference's). The cut is a DEPTH criterion, not a reality criterion --
do not read the survival fractions as purity.

Usage:
    python cmd_patch_panels.py --patch 27 --out cmd_out/patch_panels.png
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import sys
sys.path.insert(0, "/home/alex/noir_ml/mycode")
from red_pnp_deconvolve import TorchNorm  # noqa: E402

ML = Path("/home/alex/noir_ml/global/ml-decon")
BANDS = ("f435w", "f555w")
REF = {"f435w": "l160", "f555w": "l640"}


def stretch(img, soft=0.02):
    """asinh display stretch, scaled to the patch's own 99.5th percentile."""
    v = np.percentile(img, 99.5)
    return np.arcsinh(np.clip(img, 0, None) / (soft * v + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, default=Path("cmd_bands"))
    ap.add_argument("--patch", type=int, default=27)
    ap.add_argument("--out", type=Path, default=Path("cmd_out/patch_panels.png"))
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(10.2, 7.6))
    for row, band in zip(axes, BANDS):
        d = ML / f"data/m32_band_{band}"
        n = json.loads((d / "norm.json").read_text())
        obs = TorchNorm(n["observed"]).inverse(torch.from_numpy(
            np.load(d / "val_observed.npy")).double()).numpy()[:, 0]
        riv = np.load(d / "val_ideal.npy")[:, 0]
        rec = np.load(args.run_dir / band / "val_recon.npy")[:, 0]
        k = args.patch
        cols = [(obs[k], f"observed  ({band.upper()})"),
                (rec[k], "ADMM + conditional prior"),
                (riv[k], f"reference  {REF[band]}")]
        for ax, (img, title) in zip(row, cols):
            ax.imshow(stretch(img), cmap="gray_r", interpolation="nearest")
            ax.set_title(title, fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"M32 patch {args.patch} -- the two reconstructions fail "
                 "differently (sparse spikes vs. speckle)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.4)
    fig.savefig(args.out, dpi=160)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
