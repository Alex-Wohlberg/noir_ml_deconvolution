#!/usr/bin/env python3
"""What in the TRAINING SETS makes the f435w prior over-count and the f555w one under-count?

Both priors are the same architecture, same solver, same schedule -- so any
systematic difference in how many sources they commit to has to come from what
p(ideal | observed) looks like in their respective training data.

The hypothesis under test: a conditional diffusion prior learns a DETECTION
THRESHOLD, and that threshold is set by how much of its training target is
actually visible in its training conditioning. Render sources the conditioning
cannot support and the only way to fit the target is to invent them.

So the quantity to measure is not "how noisy is the sky" or "how bright are the
stars" separately, but the joint one:

    detectability = (observed amplitude at a truth source) / (observed sky sigma)

measured empirically, per source, per band -- no gain or PSF assumed.

Everything decodes through TorchNorm, which is the authoritative asinh map
(note lo_s != 0 on the observed channel: z=0 is NOT the median).
"""
import json
import numpy as np
import torch

from red_pnp_deconvolve import TorchNorm

ML = "/home/alex/noir_ml/global/ml-decon"
BANDS = {
    "F435W": f"{ML}/data/m32_sim_f435w_p128",
    "F555W": f"{ML}/data/m32_sim_f555w_p128",
}
NPATCH = 400          # patches per band; 400 x 128^2 is ~6.5M px, plenty
RNG = np.random.default_rng(0)


def clipped(a, nsig=3.0, iters=5):
    f = np.asarray(a, float).ravel()
    for _ in range(iters):
        m, s = np.median(f), f.std()
        keep = np.abs(f - m) < nsig * s
        if keep.sum() < 32:
            break
        f = f[keep]
    return float(np.median(f)), float(f.std())


def peaks(img, thr=0.0):
    """strict-ish local maxima of a 3x3 neighbourhood, above thr"""
    c = img[1:-1, 1:-1]
    ok = c > thr
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                ok &= c >= img[1 + dy:img.shape[0] - 1 + dy,
                               1 + dx:img.shape[1] - 1 + dx]
    ys, xs = np.where(ok)
    return ys + 1, xs + 1


rows = {}
for band, d in BANDS.items():
    norm = json.load(open(f"{d}/norm.json"))
    nO, nI = TorchNorm(norm["observed"]), TorchNorm(norm["ideal"])

    zo = np.load(f"{d}/train_observed.npy", mmap_mode="r")
    zi = np.load(f"{d}/train_ideal.npy", mmap_mode="r")
    idx = RNG.choice(len(zo), size=min(NPATCH, len(zo)), replace=False)
    idx.sort()
    obs = nO.inverse(torch.from_numpy(np.asarray(zo[idx, 0]))).numpy()
    tru = nI.inverse(torch.from_numpy(np.asarray(zi[idx, 0]))).numpy()

    det, flux, nsrc = [], [], []
    sky_l, sig_l = [], []
    for o, t in zip(obs, tru):
        sky, sig = clipped(o)
        sky_l.append(sky)
        sig_l.append(sig)
        ys, xs = peaks(t, 0.0)
        nsrc.append(len(ys))
        if len(ys):
            det.append((o[ys, xs] - sky) / sig)
            flux.append(t[ys, xs])
    det = np.concatenate(det)
    flux = np.concatenate(flux)

    # z-space: what the network actually sees
    zo_s = np.asarray(zo[idx, 0], np.float64)
    zi_s = np.asarray(zi[idx, 0], np.float64)
    _, zsig = clipped(zo_s[:16])

    rows[band] = dict(
        sky=np.median(sky_l), sig=np.median(sig_l),
        nsrc=np.mean(nsrc), zero=100.0 * (tru <= 0).mean(),
        det=det, flux=flux,
        beta_o=norm["observed"]["beta"], beta_i=norm["ideal"]["beta"],
        span_o=norm["observed"]["hi_s"] - norm["observed"]["lo_s"],
        span_i=norm["ideal"]["hi_s"] - norm["ideal"]["lo_s"],
        zsig=zsig,
        zo_p=np.percentile(zo_s, [1, 50, 99, 99.9]),
        zi_p=np.percentile(zi_s, [50, 99, 99.9]),
        zi_std=zi_s.std(),
    )

W = 78
print("=" * W)
print(f"TRAINING-SET COMPARISON   ({NPATCH} train patches per band, 128^2)")
print("=" * W)

print("\n-- the conditioning channel (observed) ------------------------------")
print(f"  {'':26s} {'F435W':>12s} {'F555W':>12s} {'B/V':>8s}")
for k, lab, f in [("sky", "sky level (counts)", "{:12.1f}"),
                  ("sig", "sky sigma (counts)", "{:12.2f}"),
                  ("beta_o", "asinh beta", "{:12.2f}"),
                  ("span_o", "asinh span (hi-lo)", "{:12.3f}"),
                  ("zsig", "sky sigma IN Z-UNITS", "{:12.4f}")]:
    b, v = rows["F435W"][k], rows["F555W"][k]
    print(f"  {lab:26s} " + f.format(b) + f.format(v) + f" {b / v:8.3f}")

print("\n-- the target channel (ideal / catalogue render) --------------------")
print(f"  {'':26s} {'F435W':>12s} {'F555W':>12s} {'B/V':>8s}")
for k, lab, f in [("zero", "exact-zero pixels %", "{:12.2f}"),
                  ("nsrc", "sources per 128^2 patch", "{:12.1f}"),
                  ("beta_i", "asinh beta (med nonzero)", "{:12.1f}"),
                  ("span_i", "asinh span (hi-lo)", "{:12.3f}"),
                  ("zi_std", "target std in z", "{:12.4f}")]:
    b, v = rows["F435W"][k], rows["F555W"][k]
    print(f"  {lab:26s} " + f.format(b) + f.format(v) + f" {b / v:8.3f}")

print("\n-- THE JOINT QUANTITY: is each rendered source visible in the input? -")
print("   detectability = (observed peak - sky) / sky sigma, per truth source")
print(f"  {'':26s} {'F435W':>12s} {'F555W':>12s} {'B/V':>8s}")
for lab, fn in [("median detectability", lambda a: np.median(a)),
                ("p25", lambda a: np.percentile(a, 25)),
                ("p75", lambda a: np.percentile(a, 75))]:
    b, v = fn(rows["F435W"]["det"]), fn(rows["F555W"]["det"])
    print(f"  {lab:26s} {b:12.2f} {v:12.2f} {b / v:8.3f}")
print()
for cut in (1.0, 2.0, 3.0, 5.0):
    b = 100.0 * (rows["F435W"]["det"] < cut).mean()
    v = 100.0 * (rows["F555W"]["det"] < cut).mean()
    print(f"  {'%% of targets below %.0f sigma' % cut:26s} {b:12.1f} {v:12.1f} "
          f" {b / max(v, 1e-9):8.2f}")

print("\n-- how much TRUTH FLUX sits in undetectable sources ------------------")
for band in ("F435W", "F555W"):
    r = rows[band]
    tot = r["flux"].sum()
    fr3 = 100.0 * r["flux"][r["det"] < 3.0].sum() / tot
    n3 = 100.0 * (r["det"] < 3.0).mean()
    print(f"  {band}: {n3:5.1f}% of sources carry {fr3:5.1f}% of the peak flux "
          f"and are invisible in the conditioning")

print("\n-- z-space percentiles (what the net is handed) ---------------------")
for band in ("F435W", "F555W"):
    r = rows[band]
    print(f"  {band}  observed z p1/p50/p99/p99.9 = " +
          " ".join(f"{p:.4f}" for p in r["zo_p"]))
    print(f"  {band}  ideal    z p50/p99/p99.9    = " +
          " ".join(f"{p:.4f}" for p in r["zi_p"]))
