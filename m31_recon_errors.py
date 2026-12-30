#!/usr/bin/env python3
"""
m31_recon_errors.py

Per-source and per-pixel error budget for every m31bK50 reconstruction on disk.

Reports, for each arm:
  median position error   |r_meas - r_truth| over matched pairs, px
  pixel RMSE              sqrt(mean((recon - truth)^2)) over the patch interior
  median flux error       median(recon_flux - truth_flux), 3x3 box, physical flux
  flux rel. error std     std(recon_flux/truth_flux - 1), MATCHED sources only
  completeness / purity   real / input, and real / detected

TWO THINGS THAT MAKE THESE NUMBERS COMPARABLE
---------------------------------------------
1. Every arm is detected at the TRUTH's ABSOLUTE cut, not its own 3 sigma. A
   solver emitting mostly zeros collapses its own sigma and awards itself a
   deeper cut, which flatters completeness and inflates spurious at once.
2. The input catalogue is built by running the same detector on the truth
   image, so input and measured catalogues are constructed identically.

THE POSITION ERROR IS TRUNCATED BY --match-radius. A pair only exists if it is
already within the radius, so the distribution is censored at that value and the
median is a lower bound. The default 1.0 px is the project convention and keeps
these numbers comparable to every other table; --match-radius 2.5 is also
reported so the censoring is visible rather than hidden.

FLUX RELATIVE ERROR IS SELECTION-COUPLED. It is measured over matched
detections only, so an arm with higher completeness is scored on a fainter,
harder set. Compare at matched completeness, or read it alongside the
completeness column -- never alone.

Run:
    python m31_recon_errors.py
    python m31_recon_errors.py --match-radius 2.5
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/alex/noir_ml/mycode")
sys.path.insert(0, "/home/alex/noir_ml/global/ml-decon/evaluation")
from red_pnp_deconvolve import TorchNorm, parse_indices              # noqa: E402
from benchmark_eval import (detect_and_measure, sky_stats,           # noqa: E402
                            match_catalogues)

DATA = "/home/alex/noir_ml/global/ml-decon/data/m31bK50"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--match-radius", type=float, default=1.0)
    p.add_argument("--nsigma", type=float, default=3.0)
    p.add_argument("--edge", type=int, default=4)
    p.add_argument("--sort", default="completeness",
                   choices=["completeness", "purity", "pos", "rmse", "fluxstd"])
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    n = json.loads(open(DATA + "/norm.json").read())
    ide_raw = np.load(DATA + "/val_ideal.npy")

    runs = []
    for cfg in sorted(glob.glob("*/config.json") + glob.glob("*/*/config.json")):
        d = os.path.dirname(cfg)
        if not os.path.isfile(d + "/val_recon.npy"):
            continue
        try:
            c = json.load(open(cfg))
        except Exception:
            continue
        if os.path.basename(str(c.get("data_dir") or "").rstrip("/")) != "m31bK50":
            continue
        runs.append((d, str(c.get("indices"))))

    truth_cache = {}
    rows = []
    for d, ix in runs:
        rec = np.load(d + "/val_recon.npy")
        rec = rec[:, 0] if rec.ndim == 4 else rec
        try:
            idx = parse_indices(ix, len(ide_raw))
        except Exception:
            continue
        if len(idx) != rec.shape[0]:
            continue
        key = tuple(idx)
        if key not in truth_cache:
            truth_cache[key] = TorchNorm(n["ideal"]).inverse(
                torch.from_numpy(ide_raw[idx]).to(torch.float64)).numpy()[:, 0]
        tru = truth_cache[key]
        if tru.shape[-1] != rec.shape[-1]:
            continue

        e = a.edge
        dpos, dflux, ratio = [], [], []
        n_in = n_real = n_det = 0
        se = cnt = 0.0
        for k in range(len(tru)):
            # pixel RMSE over the same interior the detector uses
            r = rec[k][e:-e, e:-e] - tru[k][e:-e, e:-e]
            se += float((r ** 2).sum()); cnt += r.size

            ip, ifx = detect_and_measure(tru[k], a.nsigma, e, 3)
            sky_t, sig_t = sky_stats(tru[k])
            thr = sky_t + a.nsigma * sig_t
            sky_i, sig_i = sky_stats(rec[k])
            ns = (thr - sky_i) / max(sig_i, 1e-30)
            mp, mfx = detect_and_measure(rec[k], ns, e, 3)
            n_in += len(ifx); n_det += len(mp)
            if not len(ifx) or not len(mp):
                continue
            for i, j in match_catalogues(ip, ifx, mp, mfx, a.match_radius):
                n_real += 1
                dpos.append(float(np.hypot(ip[i, 0] - mp[j, 0], ip[i, 1] - mp[j, 1])))
                dflux.append(float(mfx[j] - ifx[i]))
                if ifx[i] > 0:
                    ratio.append(float(mfx[j] / ifx[i]))
        if not n_real:
            continue
        dpos = np.array(dpos); dflux = np.array(dflux); ratio = np.array(ratio)
        rows.append(dict(
            dir=d, B=len(idx), ix=ix,
            # detect_and_measure returns integer pixel centres (local maxima),
            # so the position error is quantised to 0, 1, sqrt(2), 2, ... and
            # the MEDIAN is 0.000 for every arm -- true but useless. The mean
            # and the exact-pixel fraction are what separate the arms.
            pos=float(np.median(dpos)), posmean=float(np.mean(dpos)),
            pos0=100.0 * float((dpos == 0).mean()),
            rmse=float(np.sqrt(se / cnt)),
            dflux=float(np.median(dflux)),
            fluxstd=float(np.std(ratio - 1.0)),
            medratio=float(np.median(ratio)),
            compl=100.0 * n_real / max(n_in, 1),
            purity=100.0 * n_real / max(n_det, 1),
            real=n_real, det=n_det, inp=n_in))

    keymap = {"completeness": lambda r: -r["compl"], "purity": lambda r: -r["purity"],
              "pos": lambda r: r["pos"], "rmse": lambda r: r["rmse"],
              "fluxstd": lambda r: r["fluxstd"]}
    rows.sort(key=keymap[a.sort])

    print(f"m31bK50, detection at the TRUTH's absolute cut, "
          f"match radius {a.match_radius} px, edge {a.edge}")

    # ARMS ON DIFFERENT PATCHES ARE NOT COMPARABLE. Per-patch completeness on
    # this field ranges 77.7-87.3%, so an arm run on patches 32:48 can outscore
    # one run on 0:16 purely by drawing easier sky. Group by index set and rank
    # only within a group.
    groups = {}
    for r in rows:
        groups.setdefault(r["ix"], []).append(r)

    h = (f"{'run':34s}{'compl':>8s}{'purity':>8s}{'meanPos':>9s}{'exact':>7s}"
         f"{'pixRMSE':>9s}{'medDflux':>10s}{'relStd':>8s}{'medRatio':>9s}"
         f"{'real':>7s}{'false':>7s}")
    for ix, g in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        g.sort(key=keymap[a.sort])
        print(f"\n=== patches {ix}   ({len(g)} run(s), {g[0]['inp']} input sources) ===")
        print(h); print("-" * len(h))
        for r in g:
            print(f"{r['dir']:34s}{r['compl']:7.1f}%{r['purity']:7.1f}%"
                  f"{r['posmean']:9.3f}{r['pos0']:6.0f}%{r['rmse']:9.4f}"
                  f"{r['dflux']:10.4f}{r['fluxstd']:8.3f}{r['medratio']:9.3f}"
                  f"{r['real']:7d}{r['det'] - r['real']:7d}")
        bc = max(g, key=lambda r: r["compl"])
        bp = max(g, key=lambda r: r["purity"])
        print(f"  best completeness: {bc['dir']} {bc['compl']:.1f}% "
              f"(purity {bc['purity']:.1f}%)   |   best purity: {bp['dir']} "
              f"{bp['purity']:.1f}% (compl {bp['compl']:.1f}%)")


if __name__ == "__main__":
    main()
