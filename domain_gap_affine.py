#!/usr/bin/env python3
"""Is the B-band conditioning gap a fixable SCALE, or a different shape?

domain_gap_probe.py showed the real F435W conditioning sits ~0.13 in z BELOW its
training distribution at p99, while F555W lands on top of its own. That gap is
differential (B - V = -0.127), so it does not cancel in a colour.

Two possibilities, with very different price tags:
  (a) a pure affine offset in z -- the normalisation constants are wrong, fix is
      one line in make_band_patches.py, no retraining;
  (b) a genuinely different distribution SHAPE -- the sim does not look like the
      real frame, and no rescale saves it.

Test: fit z_real ~ s*z_train + t on the quantile-quantile curve and look at the
residual. A QQ plot that is straight means (a).
"""
import numpy as np, os

ML = os.environ.get("ML_DECON", "/home/alex/noir_ml/global/ml-decon")
PAIRS = {"F435W": ("m32_sim_f435w_p128", "m32_full_f435w"),
         "F555W": ("m32_sim_f555w_p128", "m32_full_f555w")}


def load(d, split):
    a = np.load(f"{ML}/data/{d}/{split}_observed.npy", mmap_mode="r")
    a = np.asarray(a[: min(256, len(a))], dtype=np.float32)
    return a[:, 0] if a.ndim == 4 else a


q = np.linspace(0.5, 99.5, 199)
print("=" * 78)
print("QQ FIT:  z_real  ~  s * z_train + t")
print("=" * 78)
res = {}
for band, (dt, dr) in PAIRS.items():
    tr, rl = load(dt, "train").ravel(), load(dr, "val").ravel()
    qt, qr = np.percentile(tr, q), np.percentile(rl, q)
    s, t = np.polyfit(qt, qr, 1)
    resid = qr - (s * qt + t)
    # how much of the gap does the affine remove?
    before = np.abs(qr - qt).mean()
    after = np.abs(resid).mean()
    print(f"\n### {band}")
    print(f"  slope s        {s:8.4f}      (1.0 = same spread)")
    print(f"  offset t       {t:+8.4f}      (0.0 = same level)")
    print(f"  mean |gap| before affine  {before:.4f}")
    print(f"  mean |gap| after  affine  {after:.4f}   ({100*(1-after/before):.0f}% removed)")
    print(f"  max residual              {np.abs(resid).max():.4f}")
    res[band] = (s, t, after)

    # where does the residual live?
    for lo, hi, lab in [(0, 50, "faint half"), (50, 90, "mid"), (90, 99.5, "bright tail")]:
        m = (q >= lo) & (q <= hi)
        print(f"    residual over {lab:12s} {np.abs(resid[m]).mean():.4f}")

print()
print("=" * 78)
print("VERDICT")
print("=" * 78)
sb, tb, ab = res["F435W"]
sv, tv, av = res["F555W"]
print(f"  F435W needs s={sb:.3f} t={tb:+.3f}   residual after {ab:.4f}")
print(f"  F555W needs s={sv:.3f} t={tv:+.3f}   residual after {av:.4f}")
print()
print(f"  differential slope  B/V = {sb/sv:.4f}")
print(f"  differential offset B-V = {tb-tv:+.4f}")
