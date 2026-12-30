"""Side-by-side of the run_sky_vs_psf.sh 2x2, on matched corners.

Image panels plus a radial-profile column measured around the brightest truth
pixel -- the halo around bright sources is a profile feature, so eyeballing one
stretch is not enough to call it present or absent.

The stretch itself decides what you see, so this emits several. asinh shows the
faint halo structure; linear at the truth's own peak shows how much flux that
halo actually carries (near none); linear clipped to a low percentile shows the
halo against the background it has to be detected above.

    python compare_sky_psf.py --dir ablate_sky_psf
    python compare_sky_psf.py --dir ablate_sky_psf --stretch linear --clip 99,99.9
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.visualization import AsinhStretch, ImageNormalize
from matplotlib.colors import Normalize

DATA = Path("/home/alex/noir_ml/global/ml-decon/data")
RUNS = [("skysub", "psf_50_true"), ("nosky", "psf_50_true"),
        ("skysub", "psf_50_epsf"), ("nosky", "psf_50_epsf")]
DATASET_DIR = {"skysub": "m31bK50", "nosky": "m31_nosky"}
INDICES = {"skysub": [88, 113, 531, 648, 972, 1038, 1187, 1308],
           "nosky": [648, 705, 1267, 1384, 1708, 1774, 1923, 2140]}


def truth_patches(dataset):
    """Denormalized ideal patches, same inverse the solver applies."""
    p = DATA / DATASET_DIR[dataset]
    n = json.loads((p / "norm.json").read_text())["ideal"]
    assert n["method"] == "asinh", n["method"]
    # val_ideal.npy is (N, 1, H, W); drop the channel axis to match val_recon
    z = np.load(p / "val_ideal.npy", mmap_mode="r")[INDICES[dataset], 0].astype(np.float64)
    s = z * (n["hi_s"] - n["lo_s"]) + n["lo_s"]
    return n["median"] + n["beta"] * np.sinh(s)


def radial_profile(img, cy, cx, rmax=12):
    """Azimuthal mean in 1px annuli about (cy, cx)."""
    yy, xx = np.ogrid[:img.shape[0], :img.shape[1]]
    r = np.hypot(yy - cy, xx - cx).astype(int)
    return np.array([img[r == k].mean() if (r == k).any() else np.nan
                     for k in range(rmax)])


def asinh_norm(truth_patch, vmax):
    """Turnover anchored on the background, not on vmax.

    `a` is where asinh bends, as a FRACTION of vmax. The star peak sits ~5
    decades above the background here, so matplotlib's default a=0.1 renders
    every panel solid black.
    """
    a = max(float(np.median(truth_patch)) / vmax, 1e-6)
    return ImageNormalize(vmin=0.0, vmax=vmax, stretch=AsinhStretch(a))


def linear_norm(truth_patch, vmax, clip):
    """Plain linear, saturating at the `clip` percentile of the TRUTH patch.

    clip=100 means the full range up to the truth's peak: honest, and it shows
    that in absolute flux the halo is nothing next to the star. Lower clips
    trade the peak away to make the halo visible against the background.
    """
    if clip >= 100.0:
        return Normalize(vmin=0.0, vmax=vmax)
    hi = float(np.percentile(truth_patch, clip))
    return Normalize(vmin=0.0, vmax=hi if hi > 0 else vmax)


def build_figure(truth, recon, norm_for, subtitle, out, half=12, logy=True):
    """One row per patch: truth, the four runs, then the radial profile."""
    n = len(truth)
    ncol = len(RUNS) + 2
    fig, ax = plt.subplots(n, ncol, figsize=(2.7 * ncol, 2.7 * n), squeeze=False)
    for i in range(n):
        t = truth[i]
        cy, cx = np.unravel_index(np.argmax(t), t.shape)
        vmax = max([t.max()] + [recon[k][i].max() for k in recon])
        norm = norm_for(t, vmax)
        box = np.s_[max(cy - half, 0):cy + half, max(cx - half, 0):cx + half]

        ax[i, 0].imshow(t[box], origin="lower", cmap="magma", norm=norm)
        ax[i, 0].set_title(f"truth (peak {t.max():.3g})", fontsize=8)
        for j, key in enumerate(RUNS, start=1):
            img = recon[key][i]
            ax[i, j].imshow(img[box], origin="lower", cmap="magma", norm=norm)
            ax[i, j].set_title(f"{key[0]} x {key[1].replace('psf_50_', '')}\n"
                               f"flux/truth={img.sum() / t.sum():.3f}  "
                               f"peak/truth={img.max() / t.max():.3f}",
                               fontsize=8)
        for a_ in ax[i, :ncol - 1]:
            a_.set_xticks([]); a_.set_yticks([])

        pa = ax[i, ncol - 1]
        plot = pa.semilogy if logy else pa.plot
        plot(radial_profile(t, cy, cx), "k-", lw=2.5, label="truth")
        # skysub drawn thick underneath, nosky thin on top: where the dataset
        # makes no difference the thin line sits exactly inside the thick one,
        # which is the result this figure exists to show.
        for key in RUNS:
            style = "-" if key[1].endswith("true") else "--"
            skysub = key[0] == "skysub"
            plot(radial_profile(recon[key][i], cy, cx), style,
                 color=("#9ecae1" if key[1].endswith("true") else "#fdae6b")
                 if skysub else ("C0" if key[1].endswith("true") else "C1"),
                 lw=4.0 if skysub else 1.2,
                 label=f"{key[0]} x {key[1].replace('psf_50_', '')}")
        pa.set_title("radial profile at brightest source"
                     + ("" if logy else " (linear y)"), fontsize=8)
        pa.set_xlabel("radius (px)", fontsize=7); pa.grid(alpha=0.3)
        pa.tick_params(labelsize=7)
        if i == 0:
            pa.legend(fontsize=6)

    fig.suptitle(subtitle + "\nThick pale line = sky-subtracted dataset, thin "
                 "line on top = raw; solid = psf_50_true, dashed = psf_50_epsf.",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path("ablate_sky_psf"))
    ap.add_argument("--stretch", default="both", choices=["asinh", "linear", "both"])
    ap.add_argument("--clip", default="100,99.9",
                    help="comma-separated truth percentiles for the linear "
                         "panels; 100 = full range to the truth's peak")
    ap.add_argument("--half", type=int, default=12,
                    help="crop half-width in px about the brightest source")
    args = ap.parse_args()

    recon = {}
    for ds, psf in RUNS:
        f = args.dir / f"{ds}_{psf}" / "val_recon.npy"
        if not f.exists():
            raise SystemExit(f"missing {f} -- run run_sky_vs_psf.sh first")
        recon[(ds, psf)] = np.load(f)[:, 0]

    truth = truth_patches("skysub")
    # The two datasets' ideal norms differ only in the train-split refit; check
    # rather than assume, since every panel below is compared on one stretch.
    delta = np.abs(truth - truth_patches("nosky")).max() / truth.max()
    print(f"[check] truth max relative difference between datasets: {delta:.2e}")

    head = (f"Same eight corners, same solver settings. Panels cropped to "
            f"{2 * args.half}px about the brightest source.")
    if args.stretch in ("asinh", "both"):
        build_figure(truth, recon, asinh_norm,
                     head + "  ASINH stretch (turnover at the background).",
                     args.dir / "sky_vs_psf_asinh.png", args.half)
    if args.stretch in ("linear", "both"):
        for clip in [float(c) for c in args.clip.split(",")]:
            tag = "full" if clip >= 100 else f"p{clip:g}".replace(".", "_")
            label = ("LINEAR stretch, 0 to the truth's peak"
                     if clip >= 100 else
                     f"LINEAR stretch, 0 to the {clip:g}th percentile of the "
                     "truth (star saturates)")
            build_figure(truth, recon,
                         lambda t, v, c=clip: linear_norm(t, v, c),
                         head + f"  {label}.",
                         args.dir / f"sky_vs_psf_linear_{tag}.png",
                         args.half, logy=(clip >= 100))

    print(f"\n{'run':26s}{'flux/truth':>12s}{'peak/truth':>12s}"
          f"{'halo r=3-6':>12s}")
    for key in RUNS:
        fl, pk, halo = [], [], []
        for i in range(len(truth)):
            t, img = truth[i], recon[key][i]
            cy, cx = np.unravel_index(np.argmax(t), t.shape)
            fl.append(img.sum() / t.sum())
            pk.append(img.max() / t.max())
            # flux in the 3-6px annulus relative to the source peak: the
            # smoothing complaint IS this number being too large.
            pr = radial_profile(img, cy, cx)
            halo.append(np.nansum(pr[3:7]) / max(img.max(), 1e-30))
        print(f"{key[0] + ' x ' + key[1]:26s}{np.mean(fl):12.3f}"
              f"{np.mean(pk):12.3f}{np.mean(halo):12.4f}")
    t_halo = []
    for i in range(len(truth)):
        t = truth[i]
        cy, cx = np.unravel_index(np.argmax(t), t.shape)
        t_halo.append(np.nansum(radial_profile(t, cy, cx)[3:7]) / t.max())
    print(f"{'truth':26s}{1.0:12.3f}{1.0:12.3f}{np.mean(t_halo):12.4f}")


if __name__ == "__main__":
    main()
