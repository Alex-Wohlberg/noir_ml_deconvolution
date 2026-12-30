"""
patch_diagnostics.py

Histogram/consistency diagnostics for a generated patch dataset. Answers two
questions the generation log cannot:

  1. Do the fluxes ALIGN? The pair must satisfy observed ~= PSF * ideal after
     gen_data's (observed - sky)/gain rescaling, so per-patch total flux should
     lie on a unit slope through the origin. A slope far from 1 means the affine
     photometry fit is wrong; excess scatter means the two images are not
     co-registered or the PSF wings are leaking across patch edges.

  2. Are there ARTIFACTS? The specific failure modes worth naming:
       - pile-up at z=0 or z=1 (a normalization that saturates rather than maps)
       - train/val histograms that disagree (a split that is not representative)
       - comb structure in the flux histogram (quantized source catalogue)
       - a saturation spike in the observed (Klong is hard-clipped at 16 bits)
       - all-zero ideal patches (empty sky, nothing for the model to learn)

Run: python patch_diagnostics.py --data-dir <dir> [--compare <dir>] [--psf FILE]
"""

import argparse
import json
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def inv(z, p):
    return p["median"] + p["beta"] * np.sinh(z * (p["hi_s"] - p["lo_s"]) + p["lo_s"])


def load(d, split, ch, step=1):
    return np.asarray(np.load(Path(d) / f"{split}_{ch}.npy", mmap_mode="r")[::step],
                      dtype=np.float64)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--compare", default=None, help="a reference dataset to overlay")
    ap.add_argument("--psf", default=None, help="PSF FITS, enables the convolution check")
    ap.add_argument("--step", type=int, default=3, help="subsample patches by this step")
    ap.add_argument("--out", default="patch_diagnostics.png")
    args = ap.parse_args()

    D = Path(args.data_dir)
    norm = json.loads((D / "norm.json").read_text())
    zo = {s: load(D, s, "observed", args.step) for s in ("train", "val")}
    zi = {s: load(D, s, "ideal", args.step) for s in ("train", "val")}
    fo = {s: inv(v, norm["observed"]) for s, v in zo.items()}
    fi = {s: inv(v, norm["ideal"]) for s, v in zi.items()}

    print(f"=== {D} ===")
    print(f"patches sampled: train {len(zo['train'])}, val {len(zo['val'])} "
          f"(every {args.step}th)")

    # ---- 1. edge pile-up: a normalization that saturates instead of mapping ---
    print("\n[1] edge pile-up in z (a healthy map has ~one pixel at each extreme)")
    for ch, z in (("observed", zo), ("ideal", zi)):
        for s in ("train", "val"):
            v = z[s].ravel()
            n = v.size
            print(f"  {ch:<9} {s:<6} z<=0: {100*np.mean(v <= 0):7.4f}%   "
                  f"z>=1: {100*np.mean(v >= 1):9.6f}%  ({int(np.sum(v >= 1))} of {n})  "
                  f"z>1: {int(np.sum(v > 1))}")

    # ---- 2. train/val agreement -------------------------------------------
    print("\n[2] train vs val distributions (the split must be representative)")
    for ch, z in (("observed", zo), ("ideal", zi)):
        qs = [1, 25, 50, 75, 99, 99.9]
        a = np.percentile(z["train"], qs)
        b = np.percentile(z["val"], qs)
        worst = np.max(np.abs(a - b))
        print(f"  {ch:<9} train {np.round(a, 4)}")
        print(f"  {'':<9} val   {np.round(b, 4)}   max |diff| = {worst:.4f}")

    # ---- 3. flux alignment -------------------------------------------------
    print("\n[3] flux alignment: per-patch sum(observed) vs sum(ideal)")
    so = fo["train"].sum(axis=(1, 2, 3))
    si = fi["train"].sum(axis=(1, 2, 3))
    keep = si > 0
    slope = float(np.sum(so[keep] * si[keep]) / np.sum(si[keep] ** 2))
    ratio = so[keep] / si[keep]
    r = float(np.corrcoef(so[keep], si[keep])[0, 1])
    print(f"  through-origin slope   {slope:.4f}   (1.0 = fluxes align)")
    print(f"  correlation            {r:.4f}")
    print(f"  per-patch ratio        median {np.median(ratio):.4f}  "
          f"p10 {np.percentile(ratio, 10):.4f}  p90 {np.percentile(ratio, 90):.4f}")

    # ---- 4. source population ---------------------------------------------
    print("\n[4] ideal source population")
    src = fi["train"][fi["train"] > 0]
    print(f"  nonzero pixels        {src.size} ({100*src.size/fi['train'].size:.2f}%)")
    print(f"  flux p1/p50/p99/max   {np.percentile(src, 1):.5g} "
          f"{np.median(src):.5g} {np.percentile(src, 99):.5g} {src.max():.5g}")
    print(f"  distinct values       {len(np.unique(src))} "
          f"(a smooth catalogue has ~as many as pixels; few = quantized)")
    empty = np.mean(fi["train"].sum(axis=(1, 2, 3)) == 0)
    print(f"  all-zero ideal patches {100*empty:.3f}%  "
          "(nothing for the model to learn in those)")

    # ---- 5. observed tail / saturation -------------------------------------
    print("\n[5] observed channel")
    v = fo["train"].ravel()
    print(f"  flux <= 0 (below fitted sky)  {100*np.mean(v <= 0):.3f}%")
    top = np.percentile(v, 99.99)
    print(f"  p99.99 {top:.5g}   max {v.max():.5g}   "
          f"pixels within 0.1% of max: {int(np.sum(v > 0.999 * v.max()))}")

    # ---- 6. forward-model check -------------------------------------------
    if args.psf:
        from astropy.io import fits
        k = fits.getdata(args.psf).astype(np.float64)
        k = k / k.sum()
        from scipy.signal import fftconvolve
        res, tot = [], []
        for j in range(min(60, len(fi["train"]))):
            blur = fftconvolve(fi["train"][j, 0], k, mode="same")
            o = fo["train"][j, 0]
            c = slice(8, -8)
            res.append(np.linalg.norm(blur[c, c] - o[c, c]) / max(np.linalg.norm(o[c, c]), 1e-30))
            tot.append(blur[c, c].sum() / max(o[c, c].sum(), 1e-30))
        print(f"\n[6] forward model  ||PSF*ideal - observed|| / ||observed||  "
              f"median {np.median(res):.4f}")
        print(f"    flux(PSF*ideal)/flux(observed) median {np.median(tot):.4f} "
              f"(interior crop, PSF wings still leak)")

    # ---- figure ------------------------------------------------------------
    fig, ax = plt.subplots(2, 3, figsize=(16.5, 9))
    for a, (ch, z, f) in zip(ax[0], (("observed", zo, fo), ("ideal", zi, fi))):
        for s, c in (("train", "C0"), ("val", "C1")):
            a.hist(z[s].ravel(), bins=200, range=(0, 1), density=True,
                   histtype="step", color=c, label=s, log=True)
        a.set_title(f"{ch}: z histogram (train vs val)", fontsize=10)
        a.set_xlabel("z"); a.legend(fontsize=8)

    a = ax[0, 2]
    a.loglog(si[keep], so[keep], ".", ms=2, alpha=0.25)
    lim = [min(si[keep].min(), so[keep].min()), max(si[keep].max(), so[keep].max())]
    a.plot(lim, lim, "r-", lw=1, label="unit slope")
    a.set_xlabel("sum(ideal flux) per patch"); a.set_ylabel("sum(observed flux)")
    a.set_title(f"flux alignment: slope {slope:.4f}, r {r:.4f}", fontsize=10)
    a.legend(fontsize=8)

    a = ax[1, 0]
    a.hist(np.log10(src), bins=200, histtype="step", color="C0", log=True)
    a.set_xlabel("log10(source flux)"); a.set_title(
        "ideal source luminosity function\n(comb teeth = quantized catalogue)", fontsize=10)

    a = ax[1, 1]
    a.hist(fo["train"].ravel(), bins=300, histtype="step", color="C0", log=True)
    a.set_xlabel("observed flux"); a.set_title(
        "observed flux histogram\n(a spike at the top = 16-bit saturation)", fontsize=10)

    a = ax[1, 2]
    a.hist(ratio, bins=120, histtype="step", color="C0")
    a.axvline(1.0, color="r", lw=1)
    a.set_xlabel("sum(observed)/sum(ideal) per patch")
    a.set_title("per-patch flux ratio", fontsize=10)

    if args.compare:
        C = Path(args.compare)
        cn = json.loads((C / "norm.json").read_text())
        for j, ch in enumerate(("observed", "ideal")):
            cz = load(C, "train", ch, args.step * 4)
            ax[0, j].hist(cz.ravel(), bins=200, range=(0, 1), density=True,
                          histtype="step", color="k", ls="--",
                          label=f"{C.name} (train)", log=True)
            ax[0, j].legend(fontsize=8)

    for a in ax.ravel():
        a.grid(alpha=0.3)
    fig.suptitle(f"{D}  —  patch diagnostics", fontsize=12)
    fig.tight_layout()
    fig.savefig(args.out, dpi=115)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
