#!/usr/bin/env python3
"""Where does the F435W 0.795 z-compression come from?

The patch normalisation anchors the NOISE FLOOR (scale_a = beta_ckpt/std_observed),
and indeed p1 matches to 0.001 in both bands. So a 0.795 slope means the real B
frame carries genuinely less bright-end dynamic range PER UNIT NOISE than the
simulation it was trained on: the sim's stars are brighter relative to its own
noise than the real frame's stars are relative to theirs.

Measured in raw counts, before any normalisation touches it.
"""
import numpy as np, os
from astropy.io import fits

ML = os.environ.get("ML_DECON", "/home/alex/noir_ml/global/ml-decon")

FRAMES = {
    "F435W sim  (train)": f"{ML}/data/m32_sim/sim_f435w_conv.fits",
    "F435W real (l160) ": None,
    "F555W sim  (train)": f"{ML}/data/m32_sim/sim_f555w_conv.fits",
    "F555W real (l640) ": None,
}
for sub in ("data/m32_l160", "data/m32_l640", "data/m32", "data"):
    for k, n in (("F435W real (l160) ", "m32b_phase_v2ef.fits"),
                 ("F555W real (l640) ", "m32v_phase_v2ef.fits")):
        p = f"{ML}/{sub}/{n}"
        if FRAMES[k] is None and os.path.exists(p):
            FRAMES[k] = p


def clipped(v, n=5):
    v = v.ravel().astype(np.float64)
    v = v[np.isfinite(v)]
    for _ in range(n):
        m, s = np.median(v), v.std()
        v = v[np.abs(v - m) < 3 * s]
    return np.median(v), v.std()


print("=" * 94)
print("RAW COUNTS -- dynamic range per unit noise, which is what the z-anchor preserves")
print("=" * 94)
print(f"  {'frame':20s} {'sky':>10s} {'sigma':>9s} {'p99':>10s} {'p99.9':>11s} "
      f"{'(p99-sky)/sig':>14s} {'(p99.9-sky)/sig':>16s}")
snr = {}
for name, path in FRAMES.items():
    if path is None or not os.path.exists(path):
        print(f"  {name:20s}  MISSING")
        continue
    d = fits.getdata(path).astype(np.float64)
    # match the 2048^2 region the patches are cut from
    if d.shape[0] > 2048:
        d = d[:2048, :2048]
    sky, sig = clipped(d)
    p99, p999 = np.percentile(d, 99), np.percentile(d, 99.9)
    a, b = (p99 - sky) / sig, (p999 - sky) / sig
    snr[name.strip()] = (a, b)
    print(f"  {name:20s} {sky:10.2f} {sig:9.3f} {p99:10.2f} {p999:11.2f} "
          f"{a:14.2f} {b:16.2f}")

print()
print("=" * 94)
print("THE RATIO THAT EXPLAINS THE z SLOPE")
print("=" * 94)
try:
    for band, tag in (("F435W", "F435W"), ("F555W", "F555W")):
        s = snr[f"{band} sim  (train)"]
        r = snr[f"{band} real (l160)"] if band == "F435W" else snr[f"{band} real (l640)"]
        print(f"  {band}:  real/sim  at p99 = {r[0]/s[0]:.3f}   at p99.9 = {r[1]/s[1]:.3f}")
    print()
    print("  Compare to the fitted z slopes: F435W 0.795, F555W 1.009.")
    print("  asinh compresses, so a flux ratio R maps to a z slope nearer 1 than R;")
    print("  the ORDERING and the band asymmetry are the point.")
except KeyError as e:
    print("  incomplete:", e)
