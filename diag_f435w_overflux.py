#!/usr/bin/env python
"""Where does the F435W 15.9% flux excess come from?

THE CONSTRAINT.  With a unit-sum PSF and gain 1 the forward model gives
`sum(x) = sum(obs) - N*sky` with NO free parameters -- EXCEPT that `sky` is an
input, and every term must be in the SAME flux domain as `x`.  So the measured
"excess" is only a reconstruction defect if the sky used was right.

THE DECISIVE TEST.  Invert the constraint.  The sky that would make the budget
balance exactly is

    sky* = (sum(obs) - sum(rec)) / N

If `sky*` lands inside the plausible range of the frame's actual background, the
excess is a sky-bookkeeping artifact and not a defect of the reconstruction.  If
`sky*` is implausible -- negative, or far outside the clipped background -- the
excess is real and lives in the sources.

Three candidate explanations, discriminated here:
  H1  SKY LEAK      -- the documented 13% per-patch sky leak, r=+0.93 with the
                       true sky.  Test: correlate the per-patch excess with the
                       per-patch observed background.
  H2  SKY BOOKKEEPING -- the solver's `--sky` is simply wrong for this domain.
                       Test: sky* vs the config sky vs the data's own background.
  H3  ASINH TOP END -- the excess is concentrated in the brightest sources.
                       Test: cumulative excess as a function of pixel brightness.

NOTE the data here is the REAL m32b/v_phase_v2ef frames, NOT the simulation, so
the simulator's sky (161/230 e-) does NOT apply.  The two arms also sit in
DIFFERENT flux domains for the same observed frame (scale_a 0.9889 joint vs
0.6744 matched), so absolute fluxes are not comparable between arms -- only
dimensionless ratios are.
"""
import json
from pathlib import Path

import numpy as np
import torch
from astropy.stats import sigma_clipped_stats

ML = Path("/home/alex/noir_ml/global/ml-decon")
RUN = Path("/home/alex/noir_ml/results/cmd_fullframe")
BANDS = ("f435w", "f555w")
PREFIX = {"joint": {"f435w": "m32_fullj", "f555w": "m32_fullj"},
          "matched": {"f435w": "m32_fullbm", "f555w": "m32_full"}}

import importlib.util
spec = importlib.util.spec_from_file_location(
    "cz", "/home/alex/noir_ml/mycode/cmd_zp_apportion.py")


def torch_norm_inverse(z, p):
    """normalized -> physical flux for one channel's norm dict."""
    if p.get("method") == "linear":
        return z * (p["hi"] - p["lo"]) + p["lo"]
    s = z * (p["hi_s"] - p["lo_s"]) + p["lo_s"]
    return p["beta"] * np.sinh(s) + p["median"]


def main():
    print("=" * 78)
    print("F435W OVER-FLUX DIAGNOSIS   (real ef frames, NOT the simulation)")
    print("=" * 78)

    for arm in ("joint", "matched"):
        for band in BANDS:
            d = ML / f"data/{PREFIX[arm][band]}_{band}"
            meta = json.loads((d / "meta.json").read_text())
            norm = json.loads((d / "norm.json").read_text())
            cfg = json.loads((RUN / f"cmd_bands_full_{arm}" / band /
                              "chunk_0000" / "config.json").read_text())
            nz = meta["normalization"]
            sky_used = float(cfg["sky"])

            obs = torch_norm_inverse(
                np.load(d / "val_observed.npy")[:, 0].astype(np.float64),
                norm["observed"])
            rec = np.load(RUN / f"cmd_bands_full_{arm}" / band / "val_recon.npy")
            rec = (rec[:, 0] if rec.ndim == 4 else rec).astype(np.float64)
            n = min(len(obs), len(rec))
            obs, rec = obs[:n], rec[:n]
            N = obs[0].size

            # --- H2: invert the constraint for the balancing sky -----------
            sky_star = (obs.sum(axis=(1, 2)) - rec.sum(axis=(1, 2))) / N
            obs_bg = np.array([sigma_clipped_stats(o, sigma=3.0, maxiters=5)[1]
                               for o in obs])
            ratio = rec.sum(axis=(1, 2)) / (obs.sum(axis=(1, 2)) - N * sky_used)

            print(f"\n--- {arm} {band}   (n={n} patches, scale_a="
                  f"{nz['scale_a']:.4f})")
            print(f"  sum/demand with the config sky        "
                  f"{np.median(ratio):8.4f}   -> dmag "
                  f"{-2.5*np.log10(np.median(ratio)):+.4f}")
            print(f"  solver --sky                          {sky_used:8.3f}")
            print(f"  sky* that balances the budget exactly {np.median(sky_star):8.3f}"
                  f"   (16/84 {np.percentile(sky_star,16):.2f}/"
                  f"{np.percentile(sky_star,84):.2f})")
            print(f"  observed frame's own clipped bg       "
                  f"{np.median(obs_bg):8.3f}   (16/84 "
                  f"{np.percentile(obs_bg,16):.2f}/"
                  f"{np.percentile(obs_bg,84):.2f})")
            print(f"  sky* - config sky                     "
                  f"{np.median(sky_star)-sky_used:+8.3f}  "
                  f"({100*(np.median(sky_star)-sky_used)/sky_used:+.1f}%)")
            print(f"  sky* as a fraction of the observed bg "
                  f"{np.median(sky_star)/np.median(obs_bg):8.4f}")
            verdict = ("PLAUSIBLE -> the excess is sky BOOKKEEPING (H2)"
                       if 0.5 < np.median(sky_star) / np.median(obs_bg) < 1.5
                       else "IMPLAUSIBLE -> the excess is REAL, in the sources")
            print(f"  VERDICT (H2): {verdict}")

            # --- H1: does the per-patch excess track the per-patch sky? ----
            exc = rec.sum(axis=(1, 2)) - (obs.sum(axis=(1, 2)) - N * sky_used)
            ok = np.isfinite(exc) & np.isfinite(obs_bg)
            r = np.corrcoef(exc[ok], obs_bg[ok])[0, 1]
            # control: does it track the patch's SOURCE content instead?
            src = np.array([np.sort(o.ravel())[-200:].sum() for o in obs])
            r_src = np.corrcoef(exc[ok], src[ok])[0, 1]
            print(f"  H1 sky leak : corr(excess, patch background) = {r:+.3f}"
                  f"   (the documented leak reads +0.93)")
            print(f"     control  : corr(excess, patch source flux) = {r_src:+.3f}")

            # --- H3: where in brightness does the excess live? -------------
            # cumulative difference rec-vs-demand, ordered by reconstruction
            # pixel brightness, as a fraction of the total excess
            flat_r = np.sort(rec.reshape(-1))[::-1]
            tot = flat_r.sum() - (obs.sum() - N * n * sky_used)
            for frac in (0.001, 0.01, 0.05, 0.25):
                k = max(int(frac * flat_r.size), 1)
                share = flat_r[:k].sum()
                print(f"  H3 top {100*frac:6.2f}% of recon pixels hold "
                      f"{100*share/flat_r.sum():6.2f}% of recon flux")
            print(f"     total excess as a fraction of recon flux: "
                  f"{100*tot/flat_r.sum():6.2f}%")


if __name__ == "__main__":
    main()
