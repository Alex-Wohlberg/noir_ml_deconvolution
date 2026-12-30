"""
population_gap.py

Does the simulated star population look like the real field's, on ONE detector?

Truth catalogues cannot be compared with a real frame, so run the same peak
finder on the four OBSERVED frames and compare counts versus peak height above
sky, plus colour of the shared peaks. Any difference is a training-set gap.

Usage: python population_gap.py
"""
import numpy as np
from astropy.io import fits
from scipy.ndimage import maximum_filter, median_filter
D = "/home/alex/noir_ml/global/ml-decon/data/"
P = {"f435w": (D+"m32_sim/sim_f435w_conv.fits", D+"m32_l160/m32b_phase_v2ef.fits"),
     "f555w": (D+"m32_sim/sim_f555w_conv.fits", D+"m32_l640/m32v_phase_v2ef.fits")}
I = {b: [np.nan_to_num(fits.getdata(f).astype(float))[:2048, :2048] for f in p] for b, p in P.items()}
E = np.array([100, 200, 400, 800, 1600, 3200, 6400, 12800, 1e9])
for b, (s, r) in I.items():
    print(f"\n{b} local peaks per bin of height above frame median (e-)   sim / real / real:sim")
    H = []
    for im in (s, r):
        h = (im - np.median(im))[(im == maximum_filter(im, 5))]; H.append(np.histogram(h, E)[0])
    for lo, a, c in zip(E, *H): print(f"   >{lo:7.0f} {a:7d} {c:7d} {c/max(a,1):6.2f}")
    q = [50, 75, 90, 95, 99, 99.9]
    print("   pixel percentiles", q, "sim", np.percentile(s, q).round(0), "real", np.percentile(r, q).round(0))
    bl = lambda im: np.median(im[:2048].reshape(16, 128, 16, 128).transpose(0, 2, 1, 3).reshape(256, -1), 1)
    print("   128px block medians: min/med/max  sim", np.percentile(bl(s), [0, 50, 100]).round(0), "real", np.percentile(bl(r), [0, 50, 100]).round(0))
for j, n in enumerate(("sim", "real")):
    b, v = I["f435w"][j], I["f555w"][j]
    m = (v == maximum_filter(v, 5)) & (v - np.median(v) > 1600)
    c = -2.5*np.log10(np.clip(b[m]-np.median(b), 1, None)/(v[m]-np.median(v)))
    print(f"{n}: instrumental B-V of peaks >1600 e- in V: p10/50/90 {np.percentile(c,[10,50,90]).round(3)} n={m.sum()}")
