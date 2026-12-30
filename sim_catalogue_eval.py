"""
sim_catalogue_eval.py

Score a reconstruction of the M32 SIMULATION against its own input star
catalogue (data/m32_sim/stars.dat), using the mentor's crowding_pred tools.

WHY THE SIMULATION AND NOT ef. stars.dat is the list the simulation was
RENDERED FROM -- verified: with the floor(X), floor(Y) convention 100.0% of its
236,437 entries land on a nonzero pixel of sim_f435w_truth.fits. It is NOT a
catalogue of the measured ef frame: only 7.4% of its 2000 brightest stars sit
near a peak in l160, against 7.3% for random positions, i.e. chance. So this
catalogue cannot be used to score l160 or any ef reconstruction. What it gives
instead is better: ABSOLUTE accuracy on the simulation, in real calibrated
magnitudes (F435W 23.6-33.2) rather than the instrumental ones every previous
comparison in this project has had to use.

Three things follow from having real magnitudes:
  * completeness can be quoted per magnitude against a KNOWN input list rather
    than against a rival's detections;
  * the Olsen+2003 crowding prediction runs on the true luminosity function
    instead of a detected (and therefore already incomplete) one, which was the
    caveat on every previous crowding estimate here;
  * photometric bias is measurable in magnitudes with a real zeropoint.

Run:
    python sim_catalogue_eval.py --run sim_out/f435w_indomain --band F435W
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
from red_pnp_deconvolve import TorchNorm, load_kernel, make_otf  # noqa: E402
from benchmark_eval import detect_and_measure, sky_stats, match_catalogues  # noqa: E402

ML = Path("/home/alex/noir_ml/global/ml-decon")
CP = ML / "evaluation/crowding_pred"
PY = "/opt/conda/miniconda3/envs/py313/bin/python"
NSIGMA, EDGE = 3.0, 4


def patch_corners(data_dir, split, n):
    """The val patches' frame coordinates, from the generator's manifest."""
    import csv
    rows = [r for r in csv.DictReader(open(data_dir / "manifest.csv"))
            if r["split"] == split]
    return [(int(r["corner_y"]), int(r["corner_x"])) for r in rows[:n]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--band", default="F435W", choices=["F435W", "F555W"])
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--psf", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    band = args.band
    dd = Path(args.data_dir or ML / f"data/m32_sim_{band.lower()}")
    psf = args.psf or f"/home/alex/noir_ml/mycode/psf_m32sim_{band.lower()}.fits"
    out = Path(args.out or f"sim_out/cat_eval_{band.lower()}")
    out.mkdir(parents=True, exist_ok=True)

    # ---- reconstruction, observed, truth, all in flux ----
    n = json.loads((dd / "norm.json").read_text())
    rec = np.load(Path(args.run) / "val_recon.npy")[:, 0]
    B = rec.shape[0]
    obs = TorchNorm(n["observed"]).inverse(
        torch.from_numpy(np.load(dd / "val_observed.npy")[:B]).double()).numpy()[:, 0]
    tru = TorchNorm(n["ideal"]).inverse(
        torch.from_numpy(np.load(dd / "val_ideal.npy")[:B]).double()).numpy()[:, 0]
    corners = patch_corners(dd, "val", B)
    P = rec.shape[-1]
    print(f"[data] {B} val patches of {P}x{P} from {dd.name}, band {band}")

    # ---- the input catalogue, restricted to those patches ----
    cat = np.loadtxt(ML / "data/m32_sim/stars.dat", skiprows=1)
    CX, CY = np.floor(cat[:, 0]).astype(int), np.floor(cat[:, 1]).astype(int)
    CM = cat[:, 2 if band == "F435W" else 3]
    # The generator uses stride 32 on 64 px patches, so patches OVERLAP and a
    # star can appear in up to four of them. Carry the catalogue INDEX through
    # so completeness counts each star once; without that n_matched exceeds the
    # number of stars in the field and the percentage is meaningless.
    keep = np.zeros(len(cat), bool)
    local = []
    for k, (cy, cx) in enumerate(corners):
        m = ((CY >= cy + EDGE) & (CY < cy + P - EDGE) &
             (CX >= cx + EDGE) & (CX < cx + P - EDGE))
        keep |= m
        for i in np.where(m)[0]:
            local.append((k, CX[i] - cx, CY[i] - cy, CM[i], int(i)))
    print(f"[cat]  {int(keep.sum())} catalogue stars inside the patch interiors "
          f"(mag {CM[keep].min():.2f}..{CM[keep].max():.2f})")

    # ---- detect on each image at ITS OWN 3-sigma cut, match to the catalogue --
    def detect(img):
        out_ = []
        for k in range(B):
            pos, flx = detect_and_measure(img[k], NSIGMA, EDGE, 3)
            for (px, py), f in zip(pos, flx):
                out_.append((k, px, py, f))
        return out_

    def score(img, label):
        det = detect(img)
        matched_idx, dmag = set(), []
        det_global = set()
        # per patch, match measured positions to catalogue positions within 1 px
        for k in range(B):
            rows_k = [r for r in local if r[0] == k]
            ip = np.array([[x, y] for (_, x, y, _, _) in rows_k],
                          dtype=float).reshape(-1, 2)
            im = np.array([m for (_, _, _, m, _) in rows_k])
            gi = [g for (_, _, _, _, g) in rows_k]
            cy, cx = corners[k]
            mp = np.array([[x, y] for (kk, x, y, f) in det if kk == k],
                          dtype=float).reshape(-1, 2)
            mf = np.array([f for (kk, x, y, f) in det if kk == k])
            for (px, py) in mp:
                det_global.add((round(px + cx), round(py + cy)))
            if not len(ip) or not len(mp):
                continue
            pairs = match_catalogues(ip, 10 ** (-0.4 * im), mp, mf, radius=1.0)
            for a, b_ in pairs:
                if gi[a] in matched_idx:
                    continue
                matched_idx.add(gi[a])
                if mf[b_] > 0:
                    dmag.append((-2.5 * np.log10(mf[b_]), im[a]))
        dmag = np.array(dmag).reshape(-1, 2)
        n_in = int(keep.sum())
        n_rec = len(matched_idx)
        n_det = len(det_global)
        compl = 100.0 * n_rec / max(n_in, 1)
        zp = np.median(dmag[:, 1] - dmag[:, 0]) if len(dmag) else np.nan
        resid = (dmag[:, 0] + zp) - dmag[:, 1] if len(dmag) else np.array([])
        print(f"  {label:24s} detected {n_det:6d}  matched {n_rec:6d}  "
              f"completeness {compl:5.1f}%  spurious {100*(n_det-n_rec)/max(n_det,1):5.1f}%  "
              f"phot scatter {np.std(resid) if len(resid) else np.nan:.3f} mag")
        return dict(label=label, completeness=compl, n_det=n_det,
                    n_matched=n_rec, zp=float(zp),
                    scatter=float(np.std(resid)) if len(resid) else float("nan"),
                    mags=dmag)

    print(f"\n[score] detection at {NSIGMA} sigma, 1 px match to the catalogue")
    res = [score(obs, "observed (blurry)"),
           score(tru, "sim truth (ceiling)"),
           score(rec, "ADMM + M32sim model")]

    # ---- the mentor's tools on the TRUE luminosity function ----
    # UNIQUE stars only. `local` repeats a star once per patch it falls in, and
    # the patches overlap (stride 32 on 64 px), so writing it verbatim hands
    # crowding_lf.py ~2.5x the true surface density. The crowding error goes as
    # sqrt(N), so that inflates the predicted sigma by ~1.57x and depresses the
    # predicted completeness -- i.e. it flatters whatever is being compared
    # against it.
    star_list = out / f"catalogue_{band}.txt"
    seen = set()
    with open(star_list, "w") as fh:
        fh.write("X Y I J H K mass\n")
        for (k, x, y, m, gi) in local:
            if gi in seen:
                continue
            seen.add(gi)
            cy, cx = corners[k]
            fh.write(f"{x+cx:10.3f} {y+cy:10.3f} {m:9.4f} {m:9.4f} "
                     f"{m:9.4f} {m:9.4f} {1.0:7.3f}\n")
    print(f"[cat]  wrote {len(seen)} UNIQUE stars for the crowding prediction "
          f"(the per-patch list has {len(local)}, inflated by patch overlap)")
    fwhm_px = 3.14 if band == "F435W" else 3.49
    for tool, extra in ((CP / "lumfunc.py", []),
                        (CP / "crowding_lf.py",
                         ["--apix", "0.05", "--seeing", f"{fwhm_px*0.05:.4f}"])):
        r = subprocess.run([PY, str(tool), str(star_list.resolve()),
                            "--binsize", "0.5", "--bands", "K",
                            "--prefix", str((out / f"true_{band}").resolve())]
                           + extra, capture_output=True, text=True, cwd=CP)
        for ln in r.stdout.strip().splitlines():
            if ln.startswith(("Wrote", "Field")):
                print(f"  [{tool.name}] {ln}")
        if r.returncode:
            print(f"  [{tool.name}] {r.stderr.strip()[:200]}")

    # ---- completeness / photometry vs magnitude ----
    edges = np.arange(np.floor(CM[keep].min()), np.ceil(CM[keep].max()) + 0.5, 0.5)
    mid = 0.5 * (edges[:-1] + edges[1:])
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    cols = {"observed (blurry)": "#999999", "sim truth (ceiling)": "#2a78d6",
            "ADMM + M32sim model": "#e87ba4"}
    for r in res:
        dm = r["mags"]
        if not len(dm):
            continue
        n_in, _ = np.histogram(CM[keep], bins=edges)
        n_rc, _ = np.histogram(dm[:, 1], bins=edges)
        c = 100.0 * n_rc / np.maximum(n_in, 1)
        ax[0].plot(mid, c, "o-", color=cols[r["label"]], ms=3, label=r["label"])
        resid = (dm[:, 0] + r["zp"]) - dm[:, 1]
        s = [np.std(resid[(dm[:, 1] >= a) & (dm[:, 1] < b)])
             if ((dm[:, 1] >= a) & (dm[:, 1] < b)).sum() > 5 else np.nan
             for a, b in zip(edges[:-1], edges[1:])]
        b_ = [np.median(resid[(dm[:, 1] >= a) & (dm[:, 1] < b)])
              if ((dm[:, 1] >= a) & (dm[:, 1] < b)).sum() > 5 else np.nan
              for a, b in zip(edges[:-1], edges[1:])]
        ax[1].plot(mid, s, "o-", color=cols[r["label"]], ms=3, label=r["label"])
        ax[2].plot(mid, b_, "o-", color=cols[r["label"]], ms=3, label=r["label"])
    # crowding_lf.py writes "<prefix>_K_crowd.txt". The version currently in the
    # repo (restored from commit 5faceb5) emits FOUR columns and no completeness
    # -- a later revision added it -- so derive completeness here from the
    # crowding error with the same tanh law, rather than assuming five columns.
    f = out / f"true_{band}_K_crowd.txt"
    if f.exists():
        cols = np.loadtxt(f, unpack=True)
        c, cnt, dens, sig = cols[:4]
        if len(cols) >= 5:
            comp = cols[4]
        else:
            sys.path.insert(0, str(CP))
            from fit_completeness import completeness_model
            comp = np.clip(completeness_model(sig, 0.5, 0.2359, 0.1238), 0, 1)
        good = cnt > 0
        ax[0].plot(c[good], 100 * comp[good], "k--", lw=1.4,
                   label="Olsen+2003 prediction")
        ax[1].plot(c[good], sig[good], "k--", lw=1.4,
                   label="Olsen+2003 predicted $\\sigma$")
    else:
        print(f"  [warn] no crowding file at {f} -- prediction not overlaid")
    ax[0].set_ylabel("completeness [%]"); ax[0].set_ylim(0, 105)
    ax[1].set_ylabel(r"photometric scatter $\sigma$ (mag)")
    ax[2].set_ylabel(r"photometric bias (mag)"); ax[2].axhline(0, color="0.4", ls="--")
    for a in ax:
        a.set_xlabel(f"{band} magnitude  (fainter →)")
        a.grid(color="0.85", lw=0.6); a.legend(fontsize=7)
    fig.suptitle(f"M32 simulation, {band} — measured against the INPUT star "
                 f"catalogue ({int(keep.sum())} stars, real magnitudes)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(out / f"catalogue_eval_{band}.png", dpi=140)
    json.dump([{k: v for k, v in r.items() if k != "mags"} for r in res],
              open(out / "metrics.json", "w"), indent=2)
    print(f"\nwrote {out}/catalogue_eval_{band}.png")


if __name__ == "__main__":
    main()
