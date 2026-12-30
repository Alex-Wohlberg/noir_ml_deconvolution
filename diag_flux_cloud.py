#!/usr/bin/env python3
"""
diag_flux_cloud.py

The flux-flux plot from photometry_benchmark.py is BIMODAL: a clean 1:1 ridge
plus a large cloud of matched sources whose recon flux sits 1-2 dex BELOW the
truth. This asks which of three mechanisms produces that cloud.

  SUPPRESSION   the solver reconstructs the source at a small fraction of its
                amplitude. Predicts peak_ratio ~ box_ratio ~ 0.01: the whole
                source is faint, core and wings alike.
  WING LOSS     the source's core survives but the surrounding pixels are
                driven onto the zero floor, so the 3x3 BOX loses the wings that
                carry most of its flux. This is the "normless pulls the bottom
                of the stars down" hypothesis. Predicts peak_ratio ~ 1 with
                box_ratio << 1, and the deficit concentrated in the 8 pixels
                around the peak.
  MISMATCH      the 1 px match linked the truth source to a nearby fabricated
                background spike rather than to its real counterpart, so the
                measured flux is the spike's. Predicts that FORCED photometry
                at the true position, and growing apertures, recover the flux
                -- and that the cloud tracks the spurious rate.

They are separable because each predicts a different signature across
(peak, 3x3 box, growing aperture, forced-at-truth-position).

Run:
    python diag_flux_cloud.py --recon m32sim_f555w_best/val_recon.npy \
        --data-dir /home/alex/noir_ml/global/ml-decon/data/m32_sim_f555w \
        --indices 0:8
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from red_pnp_deconvolve import TorchNorm, parse_indices
from benchmark_eval import detect_and_measure, match_catalogues, sky_stats

CLOUD, RIDGE = 0.10, 0.30      # recon/truth 3x3 flux ratio cuts


def box_sum(img, x, y, half, sky):
    """Sky-subtracted sum of the (2*half+1)^2 box centred on (x, y)."""
    H, W = img.shape
    y0, y1 = max(y - half, 0), min(y + half + 1, H)
    x0, x1 = max(x - half, 0), min(x + half + 1, W)
    sub = img[y0:y1, x0:x1]
    return float(sub.sum() - sky * sub.size)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--recon", action="append", required=True,
                   metavar="LABEL=PATH", help="repeatable")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--indices", default="0:8")
    p.add_argument("--nsigma", type=float, default=3.0)
    p.add_argument("--edge", type=int, default=4)
    p.add_argument("--match-radius", type=float, default=1.0)
    p.add_argument("--out-dir", type=Path, default=Path("flux_cloud_diag"))
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    n = json.loads((a.data_dir / "norm.json").read_text())
    ide_raw = np.load(a.data_dir / f"{a.split}_ideal.npy")
    idx = parse_indices(a.indices, len(ide_raw))
    ide = TorchNorm(n["ideal"]).inverse(
        torch.from_numpy(ide_raw[idx]).to(torch.float64)).numpy()[:, 0]

    for spec in a.recon:
        lab, _, path = spec.rpartition("=")
        arr = np.load(path)
        rec = (arr[:, 0] if arr.ndim == 4 else arr)[:len(idx)]
        rows = []
        for k in range(len(idx)):
            T, R = ide[k], rec[k]
            sky_t, sig_t = sky_stats(T)
            sky_r, sig_r = sky_stats(R)
            # the truth's ABSOLUTE cut, expressed in each image's own sigma
            thr = sky_t + a.nsigma * sig_t
            ns_r = (thr - sky_r) / max(sig_r, 1e-30)
            ip, ifx = detect_and_measure(T, a.nsigma, a.edge, 3)
            mp, mfx = detect_and_measure(R, ns_r, a.edge, 3)
            for i, j in match_catalogues(ip, ifx, mp, mfx, a.match_radius):
                tx, ty = int(ip[i][0]), int(ip[i][1])
                mx, my = int(mp[j][0]), int(mp[j][1])
                # neighbour context in the TRUTH: is this source blended?
                d_all = np.hypot(ip[:, 0] - tx, ip[:, 1] - ty)
                d_all[i] = np.inf
                nn = float(d_all.min()) if len(ip) > 1 else np.inf
                brighter = ifx[(d_all < 4) & (ifx > ifx[i])]
                rows.append(dict(
                    truth_box=ifx[i], recon_box=mfx[j],
                    truth_peak=float(T[ty, tx]), recon_peak=float(R[my, mx]),
                    # forced at the TRUE position, growing apertures
                    t3=box_sum(T, tx, ty, 1, sky_t), r3=box_sum(R, tx, ty, 1, sky_r),
                    t5=box_sum(T, tx, ty, 2, sky_t), r5=box_sum(R, tx, ty, 2, sky_r),
                    t9=box_sum(T, tx, ty, 4, sky_t), r9=box_sum(R, tx, ty, 4, sky_r),
                    # the 8 pixels AROUND the peak (the "wings" of the 3x3)
                    t_ring=box_sum(T, tx, ty, 1, sky_t) - float(T[ty, tx]) + sky_t,
                    r_ring=box_sum(R, tx, ty, 1, sky_r) - float(R[my, mx]) + sky_r,
                    r_peak_at_truth=float(R[ty, tx]),
                    zero_frac_3x3=float(np.mean(
                        R[max(ty-1, 0):ty+2, max(tx-1, 0):tx+2] <= 0)),
                    dpos=float(np.hypot(mx - tx, my - ty)),
                    nn_dist=nn, n_brighter_near=int(len(brighter))))
        d = {k: np.array([r[k] for r in rows]) for k in rows[0]}
        ratio = d["recon_box"] / np.maximum(d["truth_box"], 1e-30)
        cloud, ridge = ratio < CLOUD, ratio > RIDGE
        print(f"\n{'='*72}\n{lab}: {len(rows)} matched   "
              f"cloud(ratio<{CLOUD}) {cloud.sum()} ({100*cloud.mean():.1f}%)   "
              f"ridge(>{RIDGE}) {ridge.sum()} ({100*ridge.mean():.1f}%)")

        def med(mask, num, den):
            v = d[num][mask] / np.maximum(d[den][mask], 1e-30)
            return np.median(v) if mask.sum() else np.nan

        print(f"{'':26s} {'CLOUD':>10s} {'RIDGE':>10s}   <- median ratios recon/truth")
        for nm, num, den in [("peak (at own peak)", "recon_peak", "truth_peak"),
                             ("peak at TRUE pos", "r_peak_at_truth", "truth_peak"),
                             ("3x3 box", "r3", "t3"),
                             ("5x5 box", "r5", "t5"),
                             ("9x9 box", "r9", "t9"),
                             ("ring (3x3 minus peak)", "r_ring", "t_ring")]:
            print(f"  {nm:24s} {med(cloud, num, den):10.4f} {med(ridge, num, den):10.4f}")
        print(f"  {'truth 3x3 flux (median)':24s} "
              f"{np.median(d['truth_box'][cloud]):10.1f} "
              f"{np.median(d['truth_box'][ridge]):10.1f}")
        print(f"  {'match offset px':24s} {np.median(d['dpos'][cloud]):10.3f} "
              f"{np.median(d['dpos'][ridge]):10.3f}")
        print(f"  {'nearest truth nbr px':24s} {np.median(d['nn_dist'][cloud]):10.3f} "
              f"{np.median(d['nn_dist'][ridge]):10.3f}")
        print(f"  {'frac w/ brighter nbr<4px':24s} "
              f"{np.mean(d['n_brighter_near'][cloud] > 0):10.3f} "
              f"{np.mean(d['n_brighter_near'][ridge] > 0):10.3f}")
        print(f"  {'frac of 3x3 on zero floor':24s} "
              f"{np.median(d['zero_frac_3x3'][cloud]):10.3f} "
              f"{np.median(d['zero_frac_3x3'][ridge]):10.3f}")

        np.savez(a.out_dir / f"{lab.replace(' ', '_')}.npz", **d)

        # --- figure: the three signatures side by side ----------------------
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
        for m, c, nm in ((ridge, "#2a78d6", "ridge"), (cloud, "#e87ba4", "cloud")):
            ax[0].scatter(d["truth_peak"][m], d["recon_peak"][m], s=9,
                          alpha=.45, color=c, label=nm)
            ax[1].scatter(d["truth_box"][m], d["r9"][m], s=9, alpha=.45, color=c,
                          label=nm)
            ax[2].scatter(np.maximum(d["t_ring"][m], 1e-2),
                          np.maximum(d["r_ring"][m], 1e-2), s=9, alpha=.45,
                          color=c, label=nm)
        for x, t, xl, yl in [
                (ax[0], "Peak amplitude", "truth peak", "recon peak"),
                (ax[1], "FORCED 9x9 at the true position",
                 "truth 3x3 box", "recon 9x9 at truth pos"),
                (ax[2], "The 8 pixels around the peak",
                 "truth ring", "recon ring")]:
            lo = 1e-2
            hi = max(np.nanmax(d["truth_peak"]), np.nanmax(d["truth_box"])) * 2
            x.plot([lo, hi], [lo, hi], "--", color="0.4", lw=1, label="1:1")
            x.set_xscale("log"); x.set_yscale("log")
            x.set_title(t); x.set_xlabel(xl); x.set_ylabel(yl)
            x.grid(color="0.85", lw=0.6); x.legend(fontsize=8)
        fig.suptitle(f"{lab} — what distinguishes the low-flux cloud from the "
                     f"1:1 ridge", fontsize=11)
        fig.tight_layout()
        fig.savefig(a.out_dir / f"{lab.replace(' ', '_')}_cloud.png", dpi=140)
    print(f"\nwrote {a.out_dir}/")


if __name__ == "__main__":
    main()
