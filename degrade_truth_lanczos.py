#!/usr/bin/env python
"""Degrade a delta-render truth with the same lanczos3 resampling the M31f11
frames carry -- the controlled experiment for the m31-vs-m32 recovery gap.

WHY THIS DIRECTION.  Measured (characterize_sim.py, sim_noise_clean.py):

    dataset         zero%   neg%   concentration
    m32_sim_f435w   94.76   0.00   1.0000   <- pure delta catalogue render
    m31f11_f475w     0.00   5.72   0.5242   <- lanczos3 DRZ, rings negative

The two "truths" are different kinds of object, so recovery metrics measured on
them are not comparable.  To test whether the CONVENTION is what drives the gap
we would ideally re-render M31f11's truth as deltas -- but no M31f11 catalogue
exists on disk, only the FITS pair.  So the experiment has to run the other way:
take m32's delta truth, apply lanczos3, and retrain.  If recovery falls to
m31f11 levels, the convention is confirmed as the cause.

The kernel is the separable Lanczos-3 window used by AstroDrizzle:

    L(x) = sinc(x) * sinc(x/3)   for |x| < 3,  else 0

Its negative lobes are what put 5-6% negative pixels in the M31f11 truth, and
reproducing that signature is the point -- do not use a Gaussian here.

Also offers --add-sky, which restores the flat pedestal the m32 simulator puts
in `conv` and omits from `truth` (measured 163.60 +- 2.39 e-, 1.46% block
scatter, no gradient).  That is a MEASURED constant, not a fabricated floor.
"""
import argparse

import numpy as np
from astropy.io import fits
from scipy import ndimage


def lanczos3_1d(shift=0.0, n=3):
    """Separable Lanczos-3 weights for a SUB-PIXEL shift.

    CRITICAL.  Evaluated at integer offsets with shift=0 the Lanczos kernel is
    the IDENTITY -- sinc vanishes at every nonzero integer.  A first version of
    this script did exactly that and "degraded" nothing: concentration stayed
    1.0000 and the apparent 34% negative pixels were float dust at 1e-17.
    Drizzle only spreads flux because each dithered exposure lands on a
    sub-pixel offset from the output grid.  So the shift is the whole mechanism.
    """
    x = np.arange(-n, n + 1, dtype=np.float64) - shift
    w = np.where(np.abs(x) < 1e-12, 1.0, np.sinc(x) * np.sinc(x / n))
    w[np.abs(x) >= n] = 0.0
    return w / w.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-fits", required=True)
    ap.add_argument("--out-fits", required=True)
    ap.add_argument("--ndrizim", type=int, default=8,
                    help="number of dithered exposures to average, matching "
                         "the M31f11 frames' NDRIZIM=8")
    ap.add_argument("--add-sky", type=float, default=0.0,
                    help="flat pedestal to add, in the frame's own units "
                         "(m32 sim F435W: 163.60, F555W: ~240)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    with fits.open(args.in_fits) as hd:
        for h in hd:
            if h.data is not None and h.data.ndim == 2:
                hdr, src = h.header, np.asarray(h.data, np.float64)
                break
        else:
            raise SystemExit("no 2-D image")

    # Dithered exposures: each lands on its own sub-pixel offset, then drizzle
    # averages them onto the output grid.
    rng = np.random.default_rng(args.seed)
    shifts = rng.uniform(-0.5, 0.5, size=(args.ndrizim, 2))
    print(f"averaging {args.ndrizim} dithered exposures; example weights "
          f"(shift {shifts[0,0]:+.3f}):")
    w0 = lanczos3_1d(shifts[0, 0])
    print("  " + "  ".join(f"{v:+.5f}" for v in w0))
    print(f"  negative lobe sum {w0[w0<0].sum():+.5f}  (this is what rings)")

    out = np.zeros_like(src)
    for sy, sx in shifts:
        e = ndimage.convolve1d(src, lanczos3_1d(sy), axis=0, mode="constant")
        e = ndimage.convolve1d(e, lanczos3_1d(sx), axis=1, mode="constant")
        out += e
    out /= args.ndrizim

    if args.add_sky:
        out = out + args.add_sky

    def stats(a, name):
        f = a.ravel()
        top = np.argsort(f)[-300:]
        ys, xs = np.unravel_index(top, a.shape)
        cc = [a[y, x] / a[y-1:y+2, x-1:x+2].sum()
              for y, x in zip(ys, xs)
              if 1 <= y < a.shape[0]-1 and 1 <= x < a.shape[1]-1
              and a[y-1:y+2, x-1:x+2].sum() > 0]
        print(f"  {name:10s} zero% {100*(a==0).mean():7.3f}  "
              f"neg% {100*(a<0).mean():7.3f}  "
              f"conc {np.median(cc):.4f}  max {a.max():.5g}")

    print("\nbefore/after (target: m31f11's zero% 0.00, neg% 5.7, conc 0.52):")
    stats(src, "input")
    stats(out, "degraded")

    fits.PrimaryHDU(out.astype(np.float32), header=hdr).writeto(
        args.out_fits, overwrite=True)
    print(f"\nwrote {args.out_fits}")
    print("NOTE: the matching `conv` frame is UNCHANGED -- this experiment "
          "alters only the target, which is exactly the variable under test.")


if __name__ == "__main__":
    main()
