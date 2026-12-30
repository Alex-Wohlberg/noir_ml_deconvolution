"""
ef_lumfunc_compare.py

Compare our ADMM reconstruction against l160 through the LUMINOSITY FUNCTION,
using the mentor's own tools in ml-decon/evaluation/crowding_pred:
`lumfunc.py` does the binning and `crowding_lf.py` turns each catalogue into a
predicted confusion error. This script only builds the star lists they read and
collects their output.

Why the LF is the right comparison here. There is no truth for the ef frame, so
"which reconstruction is correct" is unanswerable. But the LF is what the
downstream science actually consumes -- it feeds the crowding prediction and
the star-formation-history chain in idl_to_python/ -- and two LFs can be set
against each other without a truth. Three things it exposes that the pixel
metrics do not:

  * where in magnitude the two methods start to disagree, rather than one
    pooled number;
  * whether a method INVENTS sources: fabricated background peaks show up as
    excess counts at the faint end, and nowhere else;
  * whether a method's own recovered catalogue implies a worse confusion limit
    than its rival's -- crowding_lf.py predicts the crowding error FROM the
    counts, so a method that hallucinates stars is penalised by its own output.

Star-list format is the one those scripts expect (X Y I J H K mass, whitespace,
one header line). This is single-band data, so the instrumental magnitude goes
in every band column and only K is used; the mass column is a placeholder and
no mass cut may be applied to these files.

Pixel scale: the m32 simulation is 0.005 arcsec/px (addnoise.pro, and the
default in crowding_lf.py), which makes the measured 3.41 px PSF FWHM 0.017
arcsec -- consistent with the 30 m diffraction limit at K (0.0155 arcsec). So
the tools' defaults are already right for this data.

Run:
    python ef_lumfunc_compare.py
"""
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
from red_pnp_deconvolve import TorchNorm  # noqa: E402
from benchmark_eval import detect_and_measure, sky_stats  # noqa: E402

CP = Path("/home/alex/noir_ml/global/ml-decon/evaluation/crowding_pred")
DD = Path("/home/alex/noir_ml/global/ml-decon/data/m32_ef_l160_matched")
PY = "/opt/conda/miniconda3/envs/py313/bin/python"
OUT = Path("ef_out/lumfunc")
NSIGMA, EDGE, APIX, SEEING_ARCSEC = 3.0, 4, 0.005, 0.0171   # 3.41 px * 0.005

# --data-dir / --out override these, so the same script serves the other ef
# patch sets (m32_ef_v2_f555w and friends). Their patches are cut at stride 64,
# i.e. NON-overlapping, so no dedupe step is needed here -- unlike the sim
# datasets, where stride 32 makes every adjacent pair share half its pixels.


def catalogue(img, corners, thr_from):
    """Detect on every patch at the SAME absolute cut, return global (x, y, mag).

    The cut is taken from `thr_from` (the l160 reference) and translated into
    each image's own sigma units, so all methods are measured at one depth --
    the convention photometry_benchmark.py uses and the reason its numbers are
    comparable across methods.
    """
    xs, ys, mags = [], [], []
    for k in range(img.shape[0]):
        sky_r, sig_r = sky_stats(thr_from[k])
        thr = sky_r + NSIGMA * sig_r
        sky_i, sig_i = sky_stats(img[k])
        ns = (thr - sky_i) / max(sig_i, 1e-30)
        pos, flx = detect_and_measure(img[k], ns, EDGE, 3)
        cy, cx = corners[k]
        for (px, py), f in zip(pos, flx):
            if f > 0:
                xs.append(px + cx); ys.append(py + cy)
                mags.append(-2.5 * np.log10(f))
    return np.array(xs), np.array(ys), np.array(mags)


def write_starlist(path, x, y, mag):
    """The X Y I J H K mass format lumfunc.py / crowding_lf.py read."""
    with open(path, "w") as fh:
        fh.write("X Y I J H K mass\n")
        for xx, yy, mm in zip(x, y, mag):
            fh.write(f"{xx:10.3f} {yy:10.3f} {mm:9.4f} {mm:9.4f} "
                     f"{mm:9.4f} {mm:9.4f} {1.0:7.3f}\n")


def main():
    import argparse as _ap0
    _p0 = _ap0.ArgumentParser(add_help=False)
    _p0.add_argument("--data-dir", type=Path, default=DD)
    _p0.add_argument("--out", type=Path, default=OUT)
    _known, _rest = _p0.parse_known_args()
    globals()["DD"] = _known.data_dir
    globals()["OUT"] = _known.out
    sys.argv = [sys.argv[0]] + _rest
    OUT.mkdir(parents=True, exist_ok=True)
    meta = json.loads((DD / "meta.json").read_text())
    corners = [tuple(c) for c in meta["corners"]]
    n = json.loads((DD / "norm.json").read_text())
    obs = TorchNorm(n["observed"]).inverse(
        torch.from_numpy(np.load(DD / "val_observed.npy")).to(torch.float64)).numpy()[:, 0]
    ref = TorchNorm(n["ideal"]).inverse(
        torch.from_numpy(np.load(DD / "val_ideal.npy")).to(torch.float64)).numpy()[:, 0]
    import argparse as _ap
    _p = _ap.ArgumentParser()
    _p.add_argument("--runs", nargs="+",
                    default=["admm_cond=ef_out/l160like/val_recon.npy"])
    _a = _p.parse_args()
    methods = {"ef_input": obs, "l160": ref}
    for spec in _a.runs:
        lab, _, path = spec.partition("=")
        methods[lab] = np.load(path)[:, 0]
    lists, summary = {}, {}
    for name, img in methods.items():
        x, y, m = catalogue(img, corners, ref)
        p = OUT / f"{name}.txt"
        write_starlist(p, x, y, m)
        lists[name] = p
        summary[name] = m
        print(f"[cat]  {name:10s} {len(m):6d} sources   "
              f"mag {m.min():.2f}..{m.max():.2f}")
    # ONE magnitude range for every method, or lumfunc.py derives its bins from
    # each file's own min/max and the resulting LFs cannot be divided.
    mlo = float(np.floor(min(v.min() for v in summary.values())))
    mhi = float(np.ceil(max(v.max() for v in summary.values())))
    RANGE = ["--range", str(mlo), str(mhi)]
    print(f"[bins] common magnitude range {mlo} .. {mhi}")

    # ---- the mentor's LF binning, run as-is ------------------------------
    print("\n[lumfunc.py]")
    for name, p in lists.items():
        r = subprocess.run([PY, str(CP / "lumfunc.py"), str(p.resolve()),
                            "--binsize", "0.25", "--bands", "K",
                            "--prefix", str((OUT / name).resolve())] + RANGE,
                           capture_output=True, text=True, cwd=CP)
        print("  " + (r.stdout.strip().splitlines() or ["(no output)"])[-1])
        if r.returncode:
            print("  STDERR:", r.stderr.strip()[:300])

    # ---- the mentor's crowding prediction, per method's OWN catalogue ----
    print("\n[crowding_lf.py]  predicted confusion error from each method's own counts")
    for name, p in lists.items():
        r = subprocess.run([PY, str(CP / "crowding_lf.py"), str(p.resolve()),
                            "--binsize", "0.25", "--bands", "K",
                            "--apix", str(APIX), "--seeing", str(SEEING_ARCSEC),
                            "--prefix", str((OUT / f"{name}_crowd").resolve())] + RANGE,
                           capture_output=True, text=True, cwd=CP)
        for line in r.stdout.strip().splitlines():
            if line.startswith(("Field", "Wrote")) or "sigma" in line.lower():
                print(f"  {name:10s} {line}")
        if r.returncode:
            print(f"  {name}: STDERR", r.stderr.strip()[:300])

    # ---- compare ---------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))
    _pal = ["#e87ba4", "#eda100", "#008300", "#7a3fb5"]
    colors = {"ef_input": "#999999", "l160": "#2a78d6"}
    for _i, _k in enumerate([k for k in methods if k not in colors]):
        colors[_k] = _pal[_i % len(_pal)]
    lf = {}
    for name in methods:
        f = OUT / f"{name}_K_lf.txt"
        if not f.exists():
            continue
        c, cnt = np.loadtxt(f, unpack=True)
        lf[name] = (c, cnt)
        ax[0].step(c, np.maximum(cnt, 0.1), where="mid", color=colors[name],
                   lw=1.8, label=name)
    ax[0].set_yscale("log")
    ax[0].set_xlabel("instrumental magnitude  (fainter →)")
    ax[0].set_ylabel("N per 0.25 mag bin")
    ax[0].set_title("Luminosity function (mentor's lumfunc.py)")
    ax[0].grid(color="0.85", lw=0.6); ax[0].legend(fontsize=8)

    if "l160" in lf and len(lf) > 2:
        c, n_l = lf["l160"]
        _, n_a = lf[[k for k in lf if k not in ("ef_input","l160")][0]]
        keep = n_l > 0
        ratio = np.full_like(c, np.nan)
        ratio[keep] = n_a[keep] / n_l[keep]
        ax[1].axhline(1.0, color="0.4", ls="--", lw=1)
        ax[1].step(c, ratio, where="mid", color="#e87ba4", lw=1.8)
        ax[1].set_ylim(0, 2.5)
        ax[1].set_xlabel("instrumental magnitude  (fainter →)")
        ax[1].set_ylabel("N(ADMM) / N(l160)")
        ax[1].set_title("Counts relative to l160  (1.0 = same LF)")
        ax[1].grid(color="0.85", lw=0.6)
        print("\n   mag   N(l160)  N(ADMM)   ratio")
        for cc, a, b_ in zip(c, n_l, n_a):
            if a > 0 or b_ > 0:
                print(f"  {cc:6.2f} {int(a):8d} {int(b_):8d}   "
                      f"{(b_ / a if a else float('nan')):6.2f}")
    fig.suptitle("M32 ef field — luminosity function, ADMM vs l160 "
                 "(no truth exists; this is agreement, not accuracy)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "lumfunc_compare.png", dpi=140)
    print(f"\nwrote {OUT}/lumfunc_compare.png and the mentor's *_K_lf.txt files")


if __name__ == "__main__":
    main()
