#!/usr/bin/env python3
"""The PSF is not the train/measure mismatch. What is?

The prior sees the observed frame as a second input channel in asinh-z space.
Whatever differs between the training patches and the real patches IS the domain
gap, and the candidates are separable:

  1. PSF                 -- measured in psf_band_mismatch.py, ~2-4% in L2. Not it.
  2. conditioning z distribution  -- what the network's input channel actually sees
  3. noise / depth
  4. source density (how crowded the conditioning looks)
  5. the sky pedestal

Per band, so we can also ask the question that matters for a CMD: is the gap the
SAME in both bands (cancels in colour) or different (does not)?
"""
import numpy as np, os, json

ML = os.environ.get("ML_DECON", "/home/alex/noir_ml/global/ml-decon")

PAIRS = {
    "F435W": ("m32_sim_f435w_p128", "m32_full_f435w"),
    "F555W": ("m32_sim_f555w_p128", "m32_full_f555w"),
}
PCT = [1, 50, 90, 99, 99.9, 100]


def zstats(a):
    return {f"p{p}": float(np.percentile(a, p)) for p in PCT}


def bkg_sigma(a):
    """Sigma-clipped background sigma, per patch then median."""
    out = []
    for p in a[: min(64, len(a))]:
        v = p.ravel().astype(np.float64)
        for _ in range(5):
            m, s = np.median(v), v.std()
            v = v[np.abs(v - m) < 3 * s]
        out.append(v.std())
    return float(np.median(out))


def n_peaks(a, nsig=5.0):
    """Sources per patch: local maxima above median + nsig*sigma."""
    cnt = []
    for p in a[: min(64, len(a))]:
        v = p.astype(np.float64)
        f = v.ravel()
        for _ in range(5):
            m, s = np.median(f), f.std()
            f = f[np.abs(f - m) < 3 * s]
        thr = np.median(f) + nsig * f.std()
        c = v[1:-1, 1:-1]
        ok = np.ones_like(c, bool)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy or dx:
                    ok &= c >= v[1 + dy:v.shape[0] - 1 + dy, 1 + dx:v.shape[1] - 1 + dx]
        cnt.append(int(((c > thr) & ok).sum()))
    # normalise to a 64x64 patch so the 128-px sim and the real patches compare
    scale = (64.0 * 64.0) / (a.shape[1] * a.shape[2])
    return float(np.median(cnt)) * scale


print("=" * 84)
print("DOMAIN GAP: what the PRIOR's conditioning channel sees, train vs real")
print("=" * 84)

gaps = {}
for band, (dtrain, dreal) in PAIRS.items():
    pt = f"{ML}/data/{dtrain}"
    pr = f"{ML}/data/{dreal}"
    if not (os.path.isdir(pt) and os.path.isdir(pr)):
        print(f"  {band}: missing {pt if not os.path.isdir(pt) else pr}")
        continue
    tr = np.load(f"{pt}/train_observed.npy", mmap_mode="r")
    rl = np.load(f"{pr}/val_observed.npy", mmap_mode="r")
    tr = np.asarray(tr[: min(256, len(tr))], dtype=np.float32)
    rl = np.asarray(rl[: min(256, len(rl))], dtype=np.float32)
    if tr.ndim == 4:
        tr = tr[:, 0]
    if rl.ndim == 4:
        rl = rl[:, 0]

    st, sr = zstats(tr), zstats(rl)
    print(f"\n### {band}   train={dtrain} ({tr.shape})   real={dreal} ({rl.shape})")
    print(f"  {'percentile':>12s} {'train':>10s} {'real':>10s} {'real-train':>11s}")
    for k in st:
        print(f"  {k:>12s} {st[k]:10.4f} {sr[k]:10.4f} {sr[k] - st[k]:+11.4f}")
    bt, br = bkg_sigma(tr), bkg_sigma(rl)
    nt, nr = n_peaks(tr), n_peaks(rl)
    print(f"  {'bkg sigma (z)':>12s} {bt:10.4f} {br:10.4f} {br / bt:10.3f}x")
    print(f"  {'peaks / 64px2':>12s} {nt:10.1f} {nr:10.1f} {nr / max(nt, 1e-9):10.3f}x")
    gaps[band] = dict(dp99=sr["p99"] - st["p99"], dp999=sr["p99.9"] - st["p99.9"],
                      dp50=sr["p50"] - st["p50"], sig=br / bt, dens=nr / max(nt, 1e-9))

if len(gaps) == 2:
    b, v = gaps["F435W"], gaps["F555W"]
    print()
    print("=" * 84)
    print("IS THE GAP COMMON-MODE (cancels in colour) OR DIFFERENTIAL (does not)?")
    print("=" * 84)
    print(f"  {'quantity':>22s} {'F435W':>10s} {'F555W':>10s} {'B - V':>11s}")
    for k, lab in [("dp50", "median z shift"), ("dp99", "p99 z shift"),
                   ("dp999", "p99.9 z shift"), ("sig", "noise ratio real/train"),
                   ("dens", "density ratio real/train")]:
        print(f"  {lab:>22s} {b[k]:10.4f} {v[k]:10.4f} {b[k] - v[k]:+11.4f}")
