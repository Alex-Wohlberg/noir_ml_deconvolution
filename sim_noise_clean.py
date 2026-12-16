#!/usr/bin/env python
"""Noise law and truth-sharpness, measured where NO model error can contaminate.

The forward-residual noise fit in characterize_sim.py is contaminated near
bright sources by PSF-recovery error.  Here we avoid that entirely:

  * NOISE: use only pixels whose truth neighbourhood is *exactly* empty over a
    radius wider than the PSF.  There `conv = sky + noise` with no source term,
    so Var(conv) is the pure noise variance at the sky level, and comparing it
    with Poisson's `Var = mu` (after converting to electrons) says whether the
    simulator injected photon noise or flat Gaussian noise.
    Then repeat in annuli of increasing *true* source flux to see whether the
    variance scales with signal at all.

  * SHARPNESS: the concentration of the brightest pixels of `truth` itself.
    A delta-function catalogue render gives 1.000.  Anything materially below
    that means the "truth" has already been convolved/resampled and is not a
    point-source model -- which changes what a prior trained on it can learn.
"""
import argparse
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy import ndimage


def read(path):
    with fits.open(path) as hd:
        meta = {k: hd[0].header.get(k) for k in ("EXPTIME", "BUNIT")}
        for h in hd:
            if h.header.get("BUNIT"):
                meta["BUNIT"] = h.header["BUNIT"]
            if h.header.get("EXPTIME"):
                meta["EXPTIME"] = h.header["EXPTIME"]
        for h in hd:
            if h.data is not None and h.data.ndim == 2:
                return np.asarray(h.data, np.float64), meta
    raise SystemExit(path)


def clipped(a, n=5, k=3.0):
    a = a[np.isfinite(a)]
    for _ in range(n):
        m, s = np.median(a), a.std()
        if s == 0:
            break
        a = a[np.abs(a - m) < k * s]
    return float(np.median(a)), float(a.std())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", required=True)
    ap.add_argument("--conv", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--rad", type=int, default=9,
                    help="empty-neighbourhood radius, wider than the PSF")
    ap.add_argument("--tile", type=int, default=1500)
    args = ap.parse_args()

    truth, mt = read(args.truth)
    conv, mc = read(args.conv)
    et = float(mc.get("EXPTIME") or 1.0)
    per_sec = "/S" in str(mc.get("BUNIT", "")).upper()
    to_e = et if per_sec else 1.0
    print("=" * 70)
    print(f"{args.name}   BUNIT={mc.get('BUNIT')}  EXPTIME={et}  "
          f"-> electrons x{to_e:g}")
    print("=" * 70)

    cy, cx = truth.shape[0] // 2, truth.shape[1] // 2
    h = args.tile // 2
    T = truth[cy - h:cy + h, cx - h:cx + h]
    C = conv[cy - h:cy + h, cx - h:cx + h]

    # ---- 1. TRUTH SHARPNESS -------------------------------------------
    print("\n[1] is `truth` a point-source render?")
    flat = T.ravel()
    top = np.argsort(flat)[-400:]
    ys, xs = np.unravel_index(top, T.shape)
    cons, prof = [], []
    for y, x in zip(ys, xs):
        if not (4 <= y < T.shape[0] - 4 and 4 <= x < T.shape[1] - 4):
            continue
        box = T[y - 1:y + 2, x - 1:x + 2]
        if box.sum() > 0:
            cons.append(T[y, x] / box.sum())
        prof.append(T[y - 4:y + 5, x - 4:x + 5] / max(T[y, x], 1e-30))
    cons = np.array(cons)
    print(f"  concentration (centre/3x3) over {cons.size} brightest px: "
          f"median {np.median(cons):.4f}  p10 {np.quantile(cons,0.1):.4f}")
    P = np.median(np.stack(prof), axis=0)
    print(f"  median normalised profile, central row:")
    print("   ", "  ".join(f"{v:+.4f}" for v in P[4]))
    verdict = ("DELTA render -- a true point-source catalogue"
               if np.median(cons) > 0.9 else
               "NOT a point-source render -- already convolved/resampled")
    print(f"  VERDICT: {verdict}")
    print(f"  negative pixels in truth: {(T<0).mean():.6f}  "
          f"(lanczos/sinc resampling rings negative; a render cannot)")

    # ---- 2. PURE-SKY NOISE --------------------------------------------
    print(f"\n[2] noise where truth is empty within r={args.rad} px")
    occupied = ndimage.maximum_filter(
        (np.abs(T) > 0).astype(np.uint8), size=2 * args.rad + 1) > 0
    empty = ~occupied
    frac = empty.mean()
    print(f"  usable empty fraction {frac:.5f} "
          f"({int(empty.sum())} px)")
    if empty.sum() < 500:
        print("  !! no pixel in this frame has an empty neighbourhood -- the")
        print("     truth has NO blank sky, so a pure-noise measurement is")
        print("     impossible and the 'ideal' is a filled field, not a")
        print("     sparse catalogue.")
    else:
        m, s = clipped(C[empty])
        me, se = m * to_e, s * to_e
        print(f"  sky level {m:.6g} ({me:.4g} e-)   sigma {s:.6g} "
              f"({se:.4g} e-)")
        print(f"  Poisson expectation sqrt(sky_e) = {np.sqrt(max(me,0)):.4g} e-")
        print(f"  measured / Poisson = {se/max(np.sqrt(max(me,1e-12)),1e-12):.3f}")

    # ---- 3. DOES THE VARIANCE SCALE WITH SIGNAL? -----------------------
    print(f"\n[3] does noise scale with signal?  (variance in bins of local "
          f"true flux, PSF-smoothed)")
    sm = ndimage.uniform_filter(T, size=5)
    # local variance of conv about its own local mean: removes source
    # structure without needing the PSF at all
    lm = ndimage.uniform_filter(C, size=5)
    lv = ndimage.uniform_filter(C * C, size=5) - lm * lm
    lv = np.clip(lv, 0, None) * (25 / 24)          # unbiased
    q = np.unique(np.quantile(sm, np.linspace(0, 1, 11)))
    idx = np.digitize(sm, q) - 1
    print(f"  {'local true flux':>17} {'Var(conv)_e':>14} {'mu_e':>12} "
          f"{'Var/mu':>9}")
    mb, vb = [], []
    for b in range(len(q) - 1):
        k = idx == b
        if k.sum() < 400:
            continue
        mu_e = float(np.median(lm[k])) * to_e
        v_e = float(np.median(lv[k])) * to_e ** 2
        mb.append(mu_e); vb.append(v_e)
        print(f"  {float(np.median(sm[k]))*to_e:17.6g} {v_e:14.6g} "
              f"{mu_e:12.6g} {v_e/max(mu_e,1e-12):9.3f}")
    mb, vb = np.array(mb), np.array(vb)
    if mb.size >= 3:
        a, b0 = np.polyfit(mb, vb, 1)
        pred = a * mb + b0
        r2 = 1 - ((vb - pred) ** 2).sum() / max(((vb - vb.mean()) ** 2).sum(), 1e-30)
        print(f"\n  Var_e = {a:.4g} * mu_e + {b0:.4g}   R2={r2:.3f}")
        print(f"    photon term slope {a:.4g}  "
              f"(1.0 = exact Poisson in electrons)")
        print(f"    additive floor sqrt(b0) = "
              f"{np.sqrt(b0) if b0>0 else float('nan'):.4g} e-")
        if a < 0.2:
            print("    => variance barely tracks signal: the simulator added "
                  "FLAT additive noise, not photon noise")
        elif abs(a - 1) < 0.5:
            print("    => consistent with real photon noise in electrons")
        else:
            print(f"    => super-Poisson by {a:.2f}x")


if __name__ == "__main__":
    main()
