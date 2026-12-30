#!/usr/bin/env python
"""Is the IDEAL image actually Tweedie-distributed, and what is the variance power p?

Go/no-go for Jixian's Tweedie-loss suggestion, in the style of the
cos(g, x-truth) probe in CLAUDE.md 4.4: a cheap measurement that decides
whether an expensive training run is worth starting.

THE CLAIM BEING TESTED.  A Tweedie random variable is a Poisson sum of Gammas:
N ~ Poisson(lambda) objects, each contributing Gamma-distributed mass.  For an
ideal star field that is not an analogy, it is the literal generative model --
N = how many stars land in the pixel, Z_i = each star's flux drawn from the
luminosity function.  If that is right, the ideal image's pixel distribution
must satisfy BOTH Tweedie identities with the SAME p:

    (a) variance function   Var(Y) = phi * mu^p
    (b) zero mass           P(Y = 0) = exp(-mu^(2-p) / (phi * (2-p)))

(a) and (b) are independent consequences.  Two estimates of p that agree is
evidence the family is right; two that disagree means Tweedie loss is at best
a robust heuristic here, not a likelihood.

METHOD.  mu is not observable per pixel, so estimate it leave-one-out from a
k x k neighbourhood (the self-contribution must come out: in a 95%-zero field a
single bright pixel otherwise sets its own "mean").  Bin pixels by mu_loo, then
measure Var and P(0) within each bin.  Spatially varying crowding supplies the
dynamic range in mu.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np


def to_linear(x, norm):
    """Undo the generator's ideal-channel normalization -> physical flux."""
    m = norm.get("method")
    if m == "linear":
        return x.astype(np.float64)
    if m == "asinh":
        beta, med = float(norm["beta"]), float(norm["median"])
        lo_s, hi_s = float(norm["lo_s"]), float(norm["hi_s"])
        s = x.astype(np.float64) * (hi_s - lo_s) + lo_s      # [0,1] -> asinh units
        return beta * np.sinh(s) + med
    sys.exit(f"unsupported ideal norm method {m!r}")


def loo_local_mean(img, k):
    """Leave-one-out k x k neighbourhood mean, valid interior only."""
    from scipy.ndimage import uniform_filter
    n = k * k
    tot = uniform_filter(img, size=k, mode="constant") * n
    return (tot - img) / (n - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="dataset dir with val_ideal.npy + norm.json")
    ap.add_argument("--fits", help="full ideal frame instead (already linear flux)")
    ap.add_argument("--split", default="val")
    ap.add_argument("--k", type=int, default=16, help="neighbourhood size for mu")
    ap.add_argument("--nbins", type=int, default=14)
    ap.add_argument("--max-patches", type=int, default=400)
    ap.add_argument("--min-per-bin", type=int, default=2000)
    args = ap.parse_args()

    if args.fits:
        from astropy.io import fits
        img = fits.getdata(args.fits).astype(np.float64)
        print(f"[data] {Path(args.fits).name}  {img.shape}  (linear flux, full frame)")
        x = img[None]                                         # (1, H, W)
    else:
        d = Path(args.data)
        norm = json.loads((d / "norm.json").read_text())["ideal"]
        arr = np.load(d / f"{args.split}_ideal.npy", mmap_mode="r")[: args.max_patches]
        print(f"[data] {d.name}  {arr.shape}  ideal norm: {norm.get('method')}")
        x = to_linear(np.asarray(arr)[:, 0], norm)            # (N, H, W) flux
    # Exact-zero fraction is the whole point; report it before anything else.
    zf = float((x <= 0).mean())
    print(f"[data] exact-zero (<=0) fraction: {zf:.4f}    "
          f"mean {x.mean():.4g}  var {x.var():.4g}")

    mus, vals = [], []
    pad = args.k
    for i in range(x.shape[0]):
        mu = loo_local_mean(x[i], args.k)
        sl = slice(pad, -pad)
        mus.append(mu[sl, sl].ravel())
        vals.append(x[i][sl, sl].ravel())
    mu = np.concatenate(mus)
    y = np.concatenate(vals)
    good = mu > 0
    mu, y = mu[good], y[good]
    print(f"[probe] {y.size} interior pixels, mu range "
          f"{np.percentile(mu,1):.4g} .. {np.percentile(mu,99):.4g}")

    # log-spaced bins over the central 98% of mu
    lo, hi = np.percentile(mu, 1), np.percentile(mu, 99)
    edges = np.geomspace(lo, hi, args.nbins + 1)
    idx = np.digitize(mu, edges) - 1

    rows = []
    for b in range(args.nbins):
        m = idx == b
        if m.sum() < args.min_per_bin:
            continue
        yy = y[m]
        rows.append((yy.mean(), yy.var(), float((yy <= 0).mean()), int(m.sum()),
                     float(mu[m].mean())))
    if len(rows) < 4:
        sys.exit("not enough populated bins; lower --min-per-bin")

    mean_b = np.array([r[0] for r in rows])
    var_b = np.array([r[1] for r in rows])
    p0_b = np.array([r[2] for r in rows])
    n_b = np.array([r[3] for r in rows])
    muc_b = np.array([r[4] for r in rows])

    print("\n   mu_centre    bin_mean      bin_var      P(Y=0)     n")
    for mc, mb, vb, pb, nb in zip(muc_b, mean_b, var_b, p0_b, n_b):
        print(f"  {mc:10.4g}  {mb:10.4g}  {vb:11.4g}   {pb:7.4f}  {nb:8d}")

    # SANITY GATE.  Binning by mu is only meaningful if the bin's realized mean
    # actually tracks mu.  In a sparse field the leave-one-out neighbourhood
    # mean can be almost independent of the pixel, in which case every bin has
    # the same bin_mean and the regression below fits noise with a high R^2.
    span_mu = muc_b.max() / max(muc_b.min(), 1e-30)
    span_mean = mean_b.max() / max(mean_b.min(), 1e-30)
    track = span_mean / span_mu
    print(f"\n[gate] mu spans {span_mu:.1f}x, realized bin_mean spans "
          f"{span_mean:.1f}x  ->  tracking {track:.3f}")
    if track < 0.25:
        print("[gate] *** bin_mean does NOT track mu. The neighbourhood mean "
              "carries\n"
              "       almost no information about the pixel, so the fits below "
              "are\n"
              "       regressions on noise. REJECT this configuration "
              "(raise --k, or\n"
              "       use --fits on a frame with a real density gradient).")

    # ---- (a) variance function: log Var = log phi + p log mu -------------
    ok = (mean_b > 0) & (var_b > 0)
    pa, log_phi = np.polyfit(np.log(mean_b[ok]), np.log(var_b[ok]), 1)
    pred = np.polyval([pa, log_phi], np.log(mean_b[ok]))
    r2a = 1 - ((np.log(var_b[ok]) - pred) ** 2).sum() / \
              ((np.log(var_b[ok]) - np.log(var_b[ok]).mean()) ** 2).sum()
    phi = float(np.exp(log_phi))
    print(f"\n(a) variance function  Var = phi * mu^p")
    print(f"    p = {pa:.3f}    phi = {phi:.4g}    R^2(log-log) = {r2a:.4f}")

    # ---- (b) zero mass: -log P(0) = mu^(2-p) / (phi (2-p)) ---------------
    ok2 = ok & (p0_b > 1e-4) & (p0_b < 1 - 1e-4)
    if ok2.sum() >= 4:
        lam = -np.log(p0_b[ok2])
        sb, _ = np.polyfit(np.log(mean_b[ok2]), np.log(lam), 1)
        pb_est = 2.0 - sb
        print(f"(b) zero mass  -log P(0) = mu^(2-p)/(phi(2-p))")
        print(f"    slope = {sb:.3f}  ->  p = {pb_est:.3f}   "
              f"({int(ok2.sum())} usable bins)")
    else:
        pb_est = np.nan
        print("(b) zero mass: too few bins with P(0) strictly in (0,1)")

    print("\n" + "=" * 68)
    print(f"VERDICT   p_variance = {pa:.3f}   p_zeromass = {pb_est:.3f}")
    if np.isfinite(pb_est) and abs(pa - pb_est) < 0.25 and 1.0 < pa < 2.0:
        print("  -> CONSISTENT and inside (1,2): compound Poisson-Gamma is the")
        print("     right family.  Tweedie loss is a LIKELIHOOD here, not a hack.")
    elif 1.0 < pa < 2.0:
        print("  -> p in (1,2) but the two estimators DISAGREE: the zero mass is")
        print("     not the one Tweedie predicts from the variance.  Tweedie loss")
        print("     would be a robust heuristic, not the data's likelihood.")
    else:
        print("  -> p outside (1,2): NOT compound Poisson-Gamma. Tweedie loss is")
        print("     not applicable in the form proposed.")
    print("=" * 68)


if __name__ == "__main__":
    main()
