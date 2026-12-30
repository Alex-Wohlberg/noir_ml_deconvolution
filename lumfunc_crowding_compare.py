#!/usr/bin/env python3
"""
lumfunc_crowding_compare.py

Run the mentor's crowding_pred tools -- and ONLY those -- on a reconstruction:

    lumfunc.py           luminosity function (counts vs magnitude)
    crowding_lf.py       Olsen, Blum & Rigaut (2003) confusion error predicted
                         FROM each catalogue's own counts
    fit_completeness.py  the Rathore+2025 Eq. 5 tanh completeness law fitted to
                         Olsen+2003 Fig. 14 (left panel)

This script does not reimplement any of them. It builds the star lists they
read, chooses their arguments so the units are right, invokes them as
subprocesses, and collects the output.

The dataset-agnostic successor to ef_lumfunc_compare.py, which was wired to the
ef/l160 pair. The difference that matters: ef had no truth, so its LF comparison
could only measure AGREEMENT with another reconstruction. Where a truth exists
it is included as a method, and then the LF comparison measures ACCURACY.

TWO THINGS THAT WILL SILENTLY CORRUPT THE RESULT IF IGNORED
-----------------------------------------------------------
1. OVERLAPPING PATCHES. Datasets built with stride < patch_size hand you
   patches that overlap, and a source in an overlap is detected once per patch
   it falls in. crowding_lf.py takes the field area from the X/Y span of the
   star list, so duplicates inflate the counts against a fixed area and the
   predicted confusion error rises for no physical reason. Patch-local
   positions are mapped to GLOBAL coordinates via manifest.csv and detections
   within --dedupe-radius of one another are collapsed.

2. UNITS. crowding.compCrowdError only requires that `seeing` and
   sqrt(lumArea) carry the same length unit, and it is invariant to the
   photometric zeropoint. crowding_lf.py, though, derives its area from
   span_x * span_y * apix^2, and the span of a deduped catalogue is a little
   smaller than the true footprint. So --apix is set to
   sqrt(A_true / (span_x_px * span_y_px)) and the seeing is passed as
   fwhm_px * apix. The tool's internal arithmetic is then exactly in pixels.

Single-band data: the instrumental magnitude is written into every band column
and only K is read. The mass column is a placeholder -- never apply a mass cut
to these files.

Run:
    python lumfunc_crowding_compare.py \
        --data-dir /home/alex/noir_ml/global/ml-decon/data/m32_sim_f555w \
        --indices 0:8 --psf psf_m32sim_f555w.fits \
        --method "ADMM+cond=m32sim_f555w_best/val_recon.npy" \
        --out-dir m32sim_f555w_best/lumfunc
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/alex/noir_ml/mycode")
from red_pnp_deconvolve import TorchNorm, load_kernel, parse_indices  # noqa: E402
from benchmark_eval import detect_and_measure, sky_stats  # noqa: E402

CP = Path("/home/alex/noir_ml/global/ml-decon/evaluation/crowding_pred")
PY = sys.executable
PALETTE = ["#e87ba4", "#eda100", "#008300", "#7a3fb5"]


def psf_fwhm_px(path):
    """FWHM in pixels from the radial profile's half-max crossing."""
    k = np.asarray(load_kernel(path), np.float64)
    k = k / k.max()
    c = np.array(k.shape) // 2
    yy, xx = np.mgrid[:k.shape[0], :k.shape[1]]
    r = np.hypot(yy - c[0], xx - c[1]).ravel()
    v = k.ravel()
    o = np.argsort(r)
    r, v = r[o], v[o]
    rb = np.arange(0, r.max(), 0.5)
    prof = np.array([v[(r >= a) & (r < a + 0.5)].mean()
                     if ((r >= a) & (r < a + 0.5)).any() else np.nan for a in rb])
    good = np.isfinite(prof)
    rb, prof = rb[good], prof[good]
    below = np.where(prof < 0.5)[0]
    if not len(below):
        return float("nan")
    i = below[0]
    return 2.0 * np.interp(0.5, [prof[i], prof[i - 1]], [rb[i], rb[i - 1]])


def load_corners(data_dir, split, idx):
    """Global (corner_y, corner_x) per selected patch.

    gen_data.py datasets carry a manifest.csv with a split column. The ef
    datasets are built by make_ef_patches.py instead, which tiles one region
    and records the corners in meta.json -- there is no manifest and no split
    column, and its `corners` list is in the same order as val_*.npy. Falling
    back to it keeps the ef frame usable here rather than forcing a second,
    divergent copy of this script (which is how ef_lumfunc_compare.py came to
    exist with the apix bug frozen into it).
    """
    man = data_dir / "manifest.csv"
    if man.exists():
        rows = [r for r in csv.DictReader(open(man)) if r["split"] == split]
        return [(int(rows[i]["corner_y"]), int(rows[i]["corner_x"])) for i in idx]
    meta = json.loads((data_dir / "meta.json").read_text())
    if "corners" not in meta:
        raise SystemExit(f"{data_dir} has neither manifest.csv nor "
                         f"meta.json['corners']; cannot place patches globally")
    if split != "val":
        raise SystemExit(f"meta.json['corners'] describes the tiled region "
                         f"only; --split {split} is not addressable without a "
                         f"manifest")
    cor = meta["corners"]
    return [(int(cor[i][0]), int(cor[i][1])) for i in idx]


def footprint_area_px(corners, size, edge):
    """Area of the UNION of the trimmed patch footprints, in pixels."""
    cov = set()
    for cy, cx in corners:
        for y in range(cy + edge, cy + size - edge):
            for x in range(cx + edge, cx + size - edge):
                cov.add((y, x))
    return len(cov)


def catalogue(img, corners, thr_from, nsigma, edge, dedupe,
              min_dchi2=0.0, obs=None, npsf=None):
    """Detect at the TRUTH's absolute cut, map to global coords, dedupe.

    The threshold is taken from `thr_from` (the truth) and translated into each
    image's own sigma units, so every method is measured at ONE depth. Per-image
    thresholds hand a sparse solver a deeper cut for free, which flatters its
    counts at the faint end -- exactly where an LF comparison is read.

    `min_dchi2` additionally drops any source the MEASUREMENT cannot support:
    dchi2 = f^2 * sum(psf^2) / sigma_b^2, the matched-filter SNR^2 of that
    source in the observed frame. Unlike the detection threshold, which is a
    property of the image being scored, this is a property of the DATA and is
    therefore identical for every arm -- including the truth, whose own
    sub-limit sources are undetectable by any method and do not belong in the
    denominator either. Applying it to the reconstruction alone would be the
    mirror image of the per-image-threshold trap.
    """
    xs, ys, fs = [], [], []
    for k in range(img.shape[0]):
        sky_r, sig_r = sky_stats(thr_from[k])
        thr = sky_r + nsigma * sig_r
        sky_i, sig_i = sky_stats(img[k])
        ns = (thr - sky_i) / max(sig_i, 1e-30)
        pos, flx = detect_and_measure(img[k], ns, edge, 3)
        cut = 0.0
        if min_dchi2 > 0:
            _, sig_b = sky_stats(obs[k])
            cut = float(np.sqrt(min_dchi2) * sig_b / npsf)
        cy, cx = corners[k]
        for (px, py), f in zip(pos, flx):
            if f > 0 and f >= cut:
                xs.append(px + cx)
                ys.append(py + cy)
                fs.append(f)
    x, y, f = np.array(xs), np.array(ys), np.array(fs)
    n_raw = len(x)
    if dedupe > 0 and n_raw:
        # brightest-first greedy: keep a source, suppress anything within
        # `dedupe` px of it. The brightest survivor of an overlap is the one
        # measured on the patch where it sat furthest from an edge.
        order = np.argsort(-f)
        x, y, f = x[order], y[order], f[order]
        keep = np.ones(len(x), bool)
        for i in range(len(x)):
            if not keep[i]:
                continue
            d2 = (x[i + 1:] - x[i]) ** 2 + (y[i + 1:] - y[i]) ** 2
            keep[i + 1:][d2 <= dedupe ** 2] = False
        x, y, f = x[keep], y[keep], f[keep]
    return x, y, -2.5 * np.log10(f), n_raw


def write_starlist(path, x, y, mag):
    """The X Y I J H K mass format lumfunc.py / crowding_lf.py read."""
    with open(path, "w") as fh:
        fh.write("X Y I J H K mass\n")
        for xx, yy, mm in zip(x, y, mag):
            fh.write(f"{xx:10.3f} {yy:10.3f} {mm:9.4f} {mm:9.4f} "
                     f"{mm:9.4f} {mm:9.4f} {1.0:7.3f}\n")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--indices", default="0:8")
    p.add_argument("--method", action="append", default=[], metavar="LABEL=PATH",
                   help="repeatable; PATH is an (B,1,H,W) or (B,H,W) .npy in "
                        "PHYSICAL FLUX, as admm_diffusion_deconvolve.py writes")
    p.add_argument("--psf", required=True,
                   help="PSF fits; its FWHM is the input-resolution seeing")
    p.add_argument("--deconv-fwhm", type=float, default=1.5,
                   help="effective FWHM the reconstruction is claimed to "
                        "deliver, for the second crowding curve")
    p.add_argument("--nsigma", type=float, default=3.0)
    p.add_argument("--edge", type=int, default=4)
    p.add_argument("--binsize", type=float, default=0.25)
    p.add_argument("--dedupe-radius", type=float, default=1.0, metavar="PX",
                   help="collapse detections closer than this in GLOBAL coords; "
                        "0 disables. Required whenever stride < patch size")
    p.add_argument("--min-dchi2", type=float, default=0.0, metavar="K",
                   help="drop sources the DATA cannot support: keep only those "
                        "with f^2*sum(psf^2)/sigma_b^2 >= K, the matched-filter "
                        "SNR^2 in the observed frame. Applied identically to "
                        "every arm INCLUDING the truth. 0 disables. K=4 (2 "
                        "sigma) on m32_sim_f555w removes 92%% of spurious "
                        "sources and takes purity 28.1%% -> 71.0%%; the real "
                        "sources it drops have median recon/truth flux 0.091 "
                        "(the blend cloud) while those it keeps sit at 1.021 "
                        "with ZERO cloud members. See diag_fabrication.py")
    p.add_argument("--reference-label", default="truth", metavar="LABEL",
                   help="what to call the `<split>_ideal.npy` arm. Defaults to "
                        "'truth' because on a simulation it IS one. On the m32 "
                        "ef dataset it is NOT -- val_ideal.npy there is l160, a "
                        "rival deconvolution of the same real frame -- so pass "
                        "'l160 (rival)' and read the ratio panel as AGREEMENT, "
                        "not accuracy. The label is cosmetic to the arithmetic "
                        "and load-bearing to the reader: this arm is the "
                        "denominator of every ratio and supplies the detection "
                        "threshold every other arm is measured at.")
    p.add_argument("--with-observed", action="store_true", default=False,
                   help="also draw the blurred input as an arm. Off by default: "
                        "the observed frame is the MEASUREMENT, not a candidate "
                        "catalogue, and on a log-count LF it mostly compresses "
                        "the axis the solver-vs-truth difference lives on")
    p.add_argument("--out-dir", type=Path, required=True)
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    a.out_dir.mkdir(parents=True, exist_ok=True)

    n = json.loads((a.data_dir / "norm.json").read_text())
    obs_raw = np.load(a.data_dir / f"{a.split}_observed.npy")
    ide_raw = np.load(a.data_dir / f"{a.split}_ideal.npy")
    idx = parse_indices(a.indices, len(ide_raw))
    obs = TorchNorm(n["observed"]).inverse(
        torch.from_numpy(obs_raw[idx]).to(torch.float64)).numpy()[:, 0]
    ide = TorchNorm(n["ideal"]).inverse(
        torch.from_numpy(ide_raw[idx]).to(torch.float64)).numpy()[:, 0]
    size = ide.shape[-1]
    corners = load_corners(a.data_dir, a.split, idx)

    methods = {"observed": obs} if a.with_observed else {}
    REF = a.reference_label
    methods[REF] = ide
    for spec in a.method:
        lab, _, path = spec.rpartition("=")
        arr = np.load(path)
        methods[lab] = arr[:, 0] if arr.ndim == 4 else arr

    area_px = footprint_area_px(corners, size, a.edge)
    n_naive = len(idx) * (size - 2 * a.edge) ** 2
    print(f"[geom] {len(idx)} patches of {size}x{size}, edge {a.edge}")
    print(f"[geom] union footprint {area_px} px^2; naive sum {n_naive} px^2 "
          f"-> patches overlap by {100 * (1 - area_px / n_naive):.1f}%")

    _k = np.asarray(load_kernel(a.psf), np.float64)
    npsf = float(np.sqrt(np.sum((_k / _k.sum()) ** 2)))   # matched-filter norm
    if a.min_dchi2 > 0:
        print(f"[cut]  --min-dchi2 {a.min_dchi2:g}: keeping only sources with "
              f"matched-filter SNR >= {np.sqrt(a.min_dchi2):.2f} in the observed "
              f"frame, applied to EVERY arm including the truth")

    # ---- catalogues -------------------------------------------------------
    lists, mags = {}, {}
    for name, img in methods.items():
        x, y, m, n_raw = catalogue(img, corners, ide, a.nsigma, a.edge,
                                   a.dedupe_radius, a.min_dchi2, obs, npsf)
        p = a.out_dir / f"{name.replace(' ', '_')}.txt"
        write_starlist(p, x, y, m)
        lists[name] = p
        mags[name] = m
        span = (x.max() - x.min(), y.max() - y.min())
        print(f"[cat]  {name:16s} {len(m):6d} sources "
              f"({n_raw - len(m)} duplicates dropped)   "
              f"mag {m.min():7.2f}..{m.max():6.2f}   span {span[0]:.0f}x{span[1]:.0f} px")

    # ---- units: make crowding_lf.py's span*apix^2 equal the true area ------
    x0, y0 = np.loadtxt(lists[REF], skiprows=1, usecols=(0, 1), unpack=True)
    span_x, span_y = x0.max() - x0.min(), y0.max() - y0.min()
    apix = float(np.sqrt(area_px / (span_x * span_y)))
    fwhm_in = psf_fwhm_px(a.psf)
    print(f"[unit] span {span_x:.0f}x{span_y:.0f} px -> --apix {apix:.6f} so the "
          f"tool's area equals the {area_px} px^2 footprint")
    print(f"[psf]  {Path(a.psf).name} FWHM {fwhm_in:.2f} px")

    # ONE magnitude range for every method, or lumfunc.py derives its bins from
    # each file's own min/max and the resulting LFs cannot be divided.
    mlo = float(np.floor(min(v.min() for v in mags.values())))
    mhi = float(np.ceil(max(v.max() for v in mags.values())))
    RANGE = ["--range", str(mlo), str(mhi)]
    print(f"[bins] common magnitude range {mlo} .. {mhi}")

    def run(script, extra, prefix):
        r = subprocess.run([PY, str(CP / script), str(lists[prefix[0]].resolve()),
                            "--binsize", str(a.binsize), "--bands", "K",
                            "--prefix", str((a.out_dir / prefix[1]).resolve())]
                           + RANGE + extra,
                           capture_output=True, text=True, cwd=CP)
        if r.returncode:
            print(f"  ! {script} failed: {r.stderr.strip()[:400]}")
        return r.stdout.strip()

    print("\n[lumfunc.py]")
    for name in methods:
        out = run("lumfunc.py", [], (name, name.replace(" ", "_")))
        print("  " + (out.splitlines() or ["(no output)"])[-1])

    print("\n[crowding_lf.py]  confusion error predicted from each catalogue's OWN counts")
    # SEEING IS PASSED IN PIXELS, NOT SCALED BY --apix. compCrowdError's scale
    # goes as seeing / sqrt(lumArea). crowding_lf.py builds its area as
    # span_x * span_y * apix^2, and `apix` above is chosen precisely so that
    # product equals the true union footprint IN PIXELS^2 -- so the area is
    # already numerically a pixel count and the seeing must be a pixel count
    # too. Multiplying the seeing by apix as well double-counts it and makes
    # every predicted sigma low by exactly a factor of apix. That is invisible
    # on a contiguous footprint (m31bK50: apix 0.83, sigma 21% low) and
    # catastrophic on scattered patches, where the bounding box dwarfs the
    # footprint (m32_klong 8 spread patches: apix 0.057, sigma 17.6x low).
    seeings = {"input_psf": fwhm_in, "deconv": a.deconv_fwhm}
    for name in methods:
        for tag, see in seeings.items():
            run("crowding_lf.py", ["--apix", f"{apix:.8f}", "--seeing", f"{see:.8f}"],
                (name, f"{name.replace(' ', '_')}_{tag}"))
        print(f"  {name:16s} wrote *_input_psf_K_crowd.txt and *_deconv_K_crowd.txt")

    print("\n[fit_completeness.py]  the tanh completeness law these predictions feed")
    r = subprocess.run([PY, str(CP / "fit_completeness.py"),
                        "--plot", str((a.out_dir / "completeness_fit.png").resolve())],
                       capture_output=True, text=True, cwd=CP)
    print("  " + "\n  ".join(r.stdout.strip().splitlines()))
    if r.returncode:
        print("  ! " + r.stderr.strip()[:300])

    # ---- collect and compare ----------------------------------------------
    colors = {"observed": "#999999", REF: "#2a78d6"}
    for i, k in enumerate([k for k in methods if k not in colors]):
        colors[k] = PALETTE[i % len(PALETTE)]

    lf, crowd = {}, {}
    for name in methods:
        stem = name.replace(" ", "_")
        f = a.out_dir / f"{stem}_K_lf.txt"
        if f.exists():
            lf[name] = np.loadtxt(f, unpack=True)
        c = a.out_dir / f"{stem}_input_psf_K_crowd.txt"
        if c.exists():
            m, cnt, _, err = np.loadtxt(c, unpack=True)
            crowd[name] = (m, cnt, err)

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    for name, (c, cnt) in lf.items():
        ax[0].step(c, np.maximum(cnt, 0.1), where="mid", color=colors[name],
                   lw=1.8, label=name)
    ax[0].set_yscale("log")
    ax[0].set_xlabel("instrumental magnitude  (fainter →)")
    ax[0].set_ylabel(f"N per {a.binsize} mag bin")
    ax[0].set_title("Luminosity function  (lumfunc.py)")

    if REF in lf:
        ct, nt = lf[REF]
        ax[1].axhline(1.0, color="0.4", ls="--", lw=1)
        for name, (c, cnt) in lf.items():
            if name == REF:
                continue
            ratio = np.full_like(c, np.nan)
            k = nt > 0
            ratio[k] = cnt[k] / nt[k]
            ax[1].step(c, ratio, where="mid", color=colors[name], lw=1.8, label=name)
        ax[1].set_yscale("log")
        ax[1].set_xlabel("instrumental magnitude  (fainter →)")
        ax[1].set_ylabel(f"N / N({REF})")
        ax[1].set_title(f"Counts relative to {REF}  (1.0 = same LF)")

    for name, (m, cnt, err) in crowd.items():
        k = cnt > 0
        ax[2].plot(m[k], err[k], color=colors[name], lw=1.8, label=name)
    ax[2].set_yscale("log")
    ax[2].set_xlabel("instrumental magnitude  (fainter →)")
    ax[2].set_ylabel("predicted crowding error (mag)")
    ax[2].set_title(f"crowding_lf.py at the input PSF ({fwhm_in:.1f} px)\n"
                    "each curve is predicted from ITS OWN counts")
    for x in ax:
        x.grid(color="0.85", lw=0.6)
        x.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(a.out_dir / "lumfunc_crowding.png", dpi=140)

    # ---- the table ---------------------------------------------------------
    if REF in lf:
        ct, nt = lf[REF]
        others = [k for k in lf if k != REF]
        print(f"\n{'mag':>7s} " + " ".join(f"{k:>12s}" for k in [REF] + others))
        for i, cc in enumerate(ct):
            vals = [nt[i]] + [lf[k][1][i] for k in others]
            if max(vals) > 0:
                print(f"{cc:7.2f} " + " ".join(f"{int(v):12d}" for v in vals))
        print(f"\n{'total':>7s} " +
              " ".join(f"{int(v):12d}" for v in
                       [nt.sum()] + [lf[k][1].sum() for k in others]))

    print(f"\nwrote {a.out_dir}/lumfunc_crowding.png plus the tools' own "
          f"*_K_lf.txt and *_K_crowd.txt")
    print("\nCAVEAT: every LF here is built from DETECTED sources, so all of them "
          "are incomplete at the faint end and each crowding curve is a floor "
          "predicted from an incomplete catalogue.")


if __name__ == "__main__":
    main()
