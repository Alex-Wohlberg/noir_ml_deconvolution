"""
real_scaling_check.py

At what brightness do real stars reach the network, relative to training stars?

Before the solve the real frame is multiplied by scale_a so its background
statistics match the training set's. If the same estimator is not used on both
sides, every real star arrives dimmed or brightened. This applies ONE estimator
to the sim and real observed frames and compares the implied scale with the
scale_a that was actually used, and with the star-light ratio itself.

Usage: python real_scaling_check.py
"""
import json
import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clipped_stats, mad_std
from scipy.ndimage import maximum_filter
D = "/home/alex/noir_ml/global/ml-decon/data/"
F = {"f435w": ("m32_sim/sim_f435w_conv.fits", "m32_l160/m32b_phase_v2ef.fits"), "f555w": ("m32_sim/sim_f555w_conv.fits", "m32_l640/m32v_phase_v2ef.fits")}
hp = lambda a: (lambda b: b - np.kron(b.reshape(32, 8, 32, 8).mean((1, 3)), np.ones((8, 8))))(a.reshape(256, 8, 256, 8).mean((1, 3)))
for b, p in F.items():
    s, r = [np.nan_to_num(fits.getdata(D+f).astype(float))[:2048, :2048] for f in p]
    a = json.load(open(D+f"m32_fullj_{b}/meta.json"))["normalization"]
    print(f"\n{b}: scale_a used {a['scale_a']:.4f}  target median/beta {a['target_median']:.1f}/{a['target_beta']:.2f}  real clipped median/std {a['observed_clipped_median']:.1f}/{a['observed_clipped_std']:.2f}")
    for lab, e in (("3-sigma clip std", lambda x: sigma_clipped_stats(x, sigma=3., maxiters=5)[2]), ("MAD std", mad_std), ("p50-p16", lambda x: np.subtract(*np.percentile(x, [50, 16])))):
        u, v = e(s), e(r); print(f"   {lab:17s} sim {u:8.2f} real {v:8.2f}  -> like-for-like scale {u/v:.4f}")
    pk = lambda im: np.sort((im - np.median(im))[(im == maximum_filter(im, 5))])[::-1]
    u, v = pk(s), pk(r)
    print(f"   8px-block star-light rms ratio real/sim {hp(r).std()/hp(s).std():.3f};  Nth-brightest peak real/sim:", {n: round(float(v[n]/u[n]), 3) for n in (100, 300, 1000, 3000, 6000)})
    print(f"   => star brightness seen by the network / training = {a['scale_a']*v[1000]/u[1000]:.3f} (N=1000)  {a['scale_a']*v[3000]/u[3000]:.3f} (N=3000)")
