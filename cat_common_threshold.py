#!/usr/bin/env python3
"""Catalogue completeness for the m32 sim at a COMMON ABSOLUTE threshold.

WHY THIS EXISTS. sim_catalogue_eval.py detects every image at ITS OWN 3-sigma
cut, and on this field that is not a fair comparison:

    truth        thresh 0.000   <- 94.5% exact zeros => sigma 0 => everything
    base  6.012   S  7.463   N  5.004   W  4.408
    base_dchi4 0.177   S_dchi4 0.443   N_dchi4 0.173   W_dchi4 0.115

The truth is detected infinitely deep while the arms are cut at 4.4-7.5, and
the arms are cut at DIFFERENT depths from each other (S_dchi4 at 0.443 versus
W_dchi4 at 0.115, a 3.9x span). The project convention -- detect everything at
the TRUTH's threshold -- degenerates here, because the truth is a noiseless
catalogue rendering whose sigma is exactly zero.

So instead: sweep one ABSOLUTE flux cut applied identically to every image,
including the truth, and read the arms at matched depth. Threshold sets DEPTH
only; the 3x3 box flux is still measured on each image as-is.

WHAT THE TRUTH'S CEILING MEANS. Even at threshold 0 the truth cannot score
100%: of the 1318 catalogue stars in the patch interiors, 1051 are their own
3x3 local maximum and 267 (20.3%) sit inside a BRIGHTER star's 3x3 box, so the
detector merges them. None are lost to sensitivity (0 fall below the cut). That
20.3% is the confusion limit of the detection rule itself, not a property of
any reconstruction -- which is why completeness here must be read against the
truth's own row rather than against 100%.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import maximum_filter

sys.path.insert(0, "/home/alex/noir_ml/mycode")
from red_pnp_deconvolve import TorchNorm  # noqa: E402

ML = Path("/home/alex/noir_ml/global/ml-decon")
DD = ML / "data/m32_sim_f555w_p128"
EDGE, BOX, MATCH_R = 4, 3, 1.0


def peaks_above(img, thr, edge=EDGE, box=BOX):
    """Local maxima of a box x box neighbourhood strictly above an ABSOLUTE
    threshold. Same rule as benchmark_eval.detect_and_measure, but the cut is
    given rather than derived from the image's own sigma."""
    m = (img > thr) & (img >= maximum_filter(img, size=box))
    m[:edge] = m[-edge:] = False
    m[:, :edge] = m[:, -edge:] = False
    ys, xs = np.where(m)
    return np.stack([xs, ys], 1).astype(float)


def main():
    n = json.loads((DD / "norm.json").read_text())
    load = lambda f, key: TorchNorm(n[key]).inverse(
        torch.from_numpy(np.load(DD / f)[:4]).double()).numpy()[:, 0]
    truth = load("val_ideal.npy", "ideal")
    imgs = {"truth": truth}
    for a in ("base", "S", "N", "W",
              "base_dchi4", "S_dchi4", "N_dchi4", "W_dchi4"):
        imgs[a] = np.load(f"admm_m32sim_{a}/val_recon.npy")[:, 0].astype(np.float64)

    rows = [r for r in csv.DictReader(open(DD / "manifest.csv"))
            if r["split"] == "val"][:4]
    corners = [(int(r["corner_y"]), int(r["corner_x"])) for r in rows]
    cat = np.loadtxt(ML / "data/m32_sim/stars.dat", skiprows=1)
    CX, CY = np.floor(cat[:, 0]).astype(int), np.floor(cat[:, 1]).astype(int)
    P = truth.shape[-1]

    # catalogue restricted to the patch interiors, carrying the global index so
    # a star appearing in several overlapping patches is counted ONCE
    per_patch, uniq = [], set()
    for k, (cy, cx) in enumerate(corners):
        m = ((CY >= cy + EDGE) & (CY < cy + P - EDGE) &
             (CX >= cx + EDGE) & (CX < cx + P - EDGE))
        idx = np.where(m)[0]
        uniq.update(idx.tolist())
        per_patch.append((idx, np.stack([CX[idx] - cx, CY[idx] - cy], 1).astype(float)))
    n_cat = len(uniq)

    def score(img, thr):
        # Stride 24 on a 128-px patch is 81% overlap, so ONE physical star is
        # detected in up to four patches. Both sides must be deduplicated in
        # the same frame or purity is nonsense -- counting unique catalogue
        # matches against per-patch detections put the TRUTH at 39.8% purity.
        got, det_global = set(), set()
        for k, (gidx, cpos) in enumerate(per_patch):
            cy, cx = corners[k]
            mp = peaks_above(img[k], thr)
            for x, y in mp:
                det_global.add((int(round(x + cx)), int(round(y + cy))))
            if not len(mp) or not len(cpos):
                continue
            d = np.linalg.norm(cpos[:, None, :] - mp[None, :, :], axis=2)
            # one input per measured source: nearest catalogue star per peak
            for j in range(len(mp)):
                i = int(np.argmin(d[:, j]))
                if d[i, j] <= MATCH_R:
                    got.add(int(gidx[i]))
        real, n_meas = len(got), len(det_global)
        return real, n_meas - real, n_meas

    print(f"catalogue stars in the 4 patch interiors: {n_cat}")
    for thr in (0.0, 0.5, 2.0, 5.0, 10.0):
        print(f"\n--- common absolute threshold = {thr:g} flux "
              f"(applied to EVERY image incl. the truth) ---")
        print(f"{'image':13s}{'det':>7}{'real':>7}{'false':>8}"
              f"{'compl':>8}{'of truth':>10}{'purity':>8}")
        base_real = None
        for lab, im in imgs.items():
            real, false, det = score(im, thr)
            if lab == "truth":
                base_real = real
            print(f"{lab:13s}{det:7d}{real:7d}{false:8d}{100*real/n_cat:7.1f}%"
                  f"{100*real/max(base_real,1):9.1f}%"
                  f"{100*real/max(det,1):7.1f}%")


if __name__ == "__main__":
    main()
