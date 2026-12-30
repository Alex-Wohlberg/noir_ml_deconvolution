"""
ef_lumfunc_all.py

Luminosity-function comparison across every ef reconstruction, using the
mentor's evaluation/crowding_pred tools (lumfunc.py for the binning,
crowding_lf.py for the confusion prediction).

Differs from ef_lumfunc_compare.py in one necessary way: each checkpoint builds
its ef patches in its OWN flux domain (the affine gains onto l160 run from
0.11 to 8.3e3), so before any catalogue is built each reconstruction is fitted
onto l160's scale with a gain and an offset. Without that the shared detection
threshold is meaningless -- the first attempt at this reported 0 sources for
the Klong arm because l160's absolute cut, translated through that arm's own
sigma, lands past its dynamic range.

Run:
    python ef_lumfunc_all.py --arm "F435W=ef_out/v2_f435w:m32_ef_v2_f435w" ...
"""
import argparse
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
DATA = Path("/home/alex/noir_ml/global/ml-decon/data")
PY = "/opt/conda/miniconda3/envs/py313/bin/python"
NSIGMA, EDGE, APIX, SEEING = 3.0, 4, 0.005, 0.0155     # 3.10 px * 0.005 arcsec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True,
                    metavar="LABEL=RUN:DATA_DIR")
    ap.add_argument("--out", default="ef_out/lumfunc_all")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    arms = []
    for spec in args.arm:
        lab, _, rest = spec.partition("=")
        run, _, dd = rest.partition(":")
        arms.append((lab, run, dd))

    dd0 = DATA / arms[0][2]
    meta = json.loads((dd0 / "meta.json").read_text())
    corners = [tuple(c) for c in meta["corners"]]
    n = json.loads((dd0 / "norm.json").read_text())
    obs = TorchNorm(n["observed"]).inverse(
        torch.from_numpy(np.load(dd0 / "val_observed.npy")).double()).numpy()[:, 0]
    ref = TorchNorm(n["ideal"]).inverse(
        torch.from_numpy(np.load(dd0 / "val_ideal.npy")).double()).numpy()[:, 0]

    def to_ref(a):
        A = np.stack([a.ravel(), np.ones(a.size)], 1)
        g, s = np.linalg.lstsq(A, ref.ravel(), rcond=None)[0]
        return g * a + s

    def catalogue(img):
        xs, ys, mg = [], [], []
        for k in range(img.shape[0]):
            s0, g0 = sky_stats(ref[k])
            thr = s0 + NSIGMA * g0
            s1, g1 = sky_stats(img[k])
            ns = (thr - s1) / max(g1, 1e-30)
            pos, flx = detect_and_measure(img[k], ns, EDGE, 3)
            cy, cx = corners[k]
            for (px, py), f in zip(pos, flx):
                if f > 0:
                    xs.append(px + cx); ys.append(py + cy)
                    mg.append(-2.5 * np.log10(f))
        return np.array(xs), np.array(ys), np.array(mg)

    series = [("ef_input", to_ref(obs)), ("l160", ref)]
    for lab, run, dd in arms:
        series.append((lab, to_ref(np.load(Path(run) / "val_recon.npy")[:, 0])))

    lists, mags = {}, {}
    for name, img in series:
        x, y, m = catalogue(img)
        p = out / f"{name}.txt"
        with open(p, "w") as fh:
            fh.write("X Y I J H K mass\n")
            for xx, yy, mm in zip(x, y, m):
                fh.write(f"{xx:10.3f} {yy:10.3f} {mm:9.4f} {mm:9.4f} "
                         f"{mm:9.4f} {mm:9.4f} {1.0:7.3f}\n")
        lists[name], mags[name] = p, m
        print(f"[cat] {name:14s} {len(m):6d} sources  mag {m.min():.2f}..{m.max():.2f}")

    mlo = float(np.floor(min(v.min() for v in mags.values())))
    mhi = float(np.ceil(max(v.max() for v in mags.values())))
    RANGE = ["--range", str(mlo), str(mhi)]
    print(f"[bins] common range {mlo} .. {mhi}\n")

    for name, p in lists.items():
        for tool, pref in ((CP / "lumfunc.py", name),
                           (CP / "crowding_lf.py", f"{name}_crowd")):
            cmd = [PY, str(tool), str(p.resolve()), "--binsize", "0.25",
                   "--bands", "K", "--prefix", str((out / pref).resolve())] + RANGE
            if "crowding" in tool.name:
                cmd += ["--apix", str(APIX), "--seeing", str(SEEING)]
            r = subprocess.run(cmd, capture_output=True, text=True, cwd=CP)
            if r.returncode:
                print(f"  {name} {tool.name}: {r.stderr.strip()[:200]}")

    # ---- table + figure ----
    lf = {}
    for name, _ in series:
        f = out / f"{name}_K_lf.txt"
        if f.exists():
            lf[name] = np.loadtxt(f, unpack=True)
    c, n_l = lf["l160"]
    print(f"{'mag':>6}" + "".join(f"{k:>15}" for k in lf if k != "l160")
          + f"{'l160':>10}")
    for i, cc in enumerate(c):
        if n_l[i] > 5 or any(v[1][i] > 5 for v in lf.values()):
            row = f"{cc:6.2f}"
            for k in lf:
                if k != "l160":
                    row += f"{int(lf[k][1][i]):>8d}{lf[k][1][i]/max(n_l[i],1):>7.2f}"
            row += f"{int(n_l[i]):>10d}"
            print(row)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    pal = {"ef_input": "#999999", "l160": "#2a78d6"}
    extra = ["#e87ba4", "#eda100", "#008300", "#7a3fb5"]
    for i, k in enumerate([k for k in lf if k not in pal]):
        pal[k] = extra[i % len(extra)]
    for k, (cc, cnt) in lf.items():
        ax[0].step(cc, np.maximum(cnt, 0.1), where="mid", color=pal[k], lw=1.8, label=k)
        if k not in ("l160", "ef_input"):
            r = np.full_like(cc, np.nan)
            m = n_l > 0
            r[m] = cnt[m] / n_l[m]
            ax[1].step(cc, r, where="mid", color=pal[k], lw=1.8, label=k)
    ax[0].set_yscale("log"); ax[0].legend(fontsize=8)
    ax[0].set_xlabel("instrumental magnitude  (fainter →)")
    ax[0].set_ylabel("N per 0.25 mag bin")
    ax[0].set_title("Luminosity function (mentor's lumfunc.py)")
    ax[1].axhline(1.0, color="0.4", ls="--", lw=1); ax[1].set_ylim(0, 3)
    ax[1].set_xlabel("instrumental magnitude  (fainter →)")
    ax[1].set_ylabel("N / N(l160)"); ax[1].legend(fontsize=8)
    ax[1].set_title("Counts relative to l160")
    for a in ax:
        a.grid(color="0.85", lw=0.6)
    fig.suptitle("M32 ef frame — luminosity functions, all arms mapped to "
                 "l160's scale (l160 is a rival, not a truth)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "lumfunc.png", dpi=140)
    print(f"\nwrote {out}/lumfunc.png")


if __name__ == "__main__":
    main()
