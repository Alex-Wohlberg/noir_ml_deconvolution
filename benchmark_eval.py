"""
benchmark_eval.py

The proposed benchmark pipeline for evaluating deconvolved images,
implemented step-for-step:

  1. Benchmark dataset: patches of a given size (--patch-size, reported)
  2. Detection threshold: N sigma above sky (--nsigma, default 3)
  3. Identify pixels above threshold
  4. For each such pixel, flux = total value in the 3x3 box centred on it.
     Fainter pixels inside that box are NOT independent peaks (a pixel counts
     as a peak only if it is the maximum of its own 3x3 neighbourhood)
  5. Match the derived (position, flux) list against the input list within a
     1-pixel radius
  6. Where several input sources match one measured source, keep the one with
     the most similar flux; that input counts as DETECTED
  7. Photometric error = scatter of the flux differences over the matches
  8. Completeness = N_recovered / N_input

The INPUT list is obtained by running the identical steps 2-4 on the truth
image, so input and measured catalogues are constructed the same way and the
comparison is not biased by differing detection machinery.

Sweeping --nsigma traces completeness against photometric error, which is the
crowded-field diagnostic: a method that reaches a given completeness at
smaller scatter is genuinely deeper.

Usage:
  python benchmark_eval.py \
      --recon "cond_sample_out/*_cond.fits" --label "conditional sampler" \
      --truth-dir patches/sharp/fits

  # sweep the threshold and plot completeness vs photometric error
  python benchmark_eval.py --recon "..." --label "..." \
      --sweep 1 1.5 2 3 4 5 7 10 15 20
"""

import argparse
import csv
import glob
import os
import re

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from astropy.io import fits
from scipy.ndimage import maximum_filter


SUFFIX = re.compile(r"_(cond|condpnp|graikos|pnp|sgpnp|diffpnp|deconv|"
                    r"reweighted|l1only|spaced|linear|strength)\.fits$")


# ----------------------------------------------------------------------------
# Steps 2-4: detection and 3x3 aperture flux
# ----------------------------------------------------------------------------
def sky_stats(img, nclip=5, k=3.0):
    """Sigma-clipped sky level and noise."""
    a = np.asarray(img, dtype=np.float64).ravel().copy()
    for _ in range(nclip):
        m, s = np.median(a), np.std(a)
        keep = np.abs(a - m) < k * s
        if keep.sum() in (0, a.size):
            break
        a = a[keep]
    return float(np.median(a)), float(np.std(a))


def detect_and_measure(img, nsigma, edge=1, box=3):
    """Steps 2-4.

    Returns (positions (N,2) as (x, y), fluxes (N,)).

      step 2: threshold = sky + nsigma * sigma_sky
      step 3: pixels above it
      step 4: a pixel is a PEAK only if it is the maximum of its own box x box
              neighbourhood -- this is what stops a fainter pixel inside the
              same 3x3 from being counted as its own source. The flux is then
              the SUM of that box x box region (sky-subtracted).
    """
    sky, sig = sky_stats(img)
    thr = sky + nsigma * sig                                    # step 2
    above = img > thr                                           # step 3
    ismax = img >= maximum_filter(img, size=box)                # step 4
    peaks = above & ismax
    H, W = img.shape
    r = box // 2
    pos, flx = [], []
    ys, xs = np.where(peaks)
    for y0, x0 in zip(ys, xs):
        if x0 < edge or x0 >= W - edge or y0 < edge or y0 >= H - edge:
            continue
        sub = img[y0 - r:y0 + r + 1, x0 - r:x0 + r + 1]
        pos.append((float(x0), float(y0)))
        flx.append(float(sub.sum() - sky * sub.size))           # step 4 flux
    return np.asarray(pos).reshape(-1, 2), np.asarray(flx)


# ----------------------------------------------------------------------------
# Steps 5-6: matching
# ----------------------------------------------------------------------------
def match_catalogues(in_pos, in_flx, ms_pos, ms_flx, radius=1.0):
    """Steps 5-6.

      step 5: an input source matches a measured source if it lies within
              `radius` pixels of it
      step 6: if SEVERAL input sources fall within the radius of the same
              measured source, keep the one whose flux is most similar --
              compared in log flux, so the choice is scale-free and a factor
              of 2 counts the same at any brightness

    Each input source may be used at most once. Returns a list of
    (input index, measured index).
    """
    pairs, used_in = [], set()
    order = np.argsort(ms_flx)[::-1] if len(ms_flx) else []     # bright first
    for j in order:
        if len(in_pos) == 0:
            break
        d = np.hypot(in_pos[:, 0] - ms_pos[j, 0],
                     in_pos[:, 1] - ms_pos[j, 1])
        cand = np.where((d <= radius))[0]
        cand = np.array([c for c in cand if c not in used_in])
        if cand.size == 0:
            continue
        if cand.size == 1:
            best = cand[0]
        else:                                                   # step 6
            fm = max(ms_flx[j], 1e-30)
            score = np.abs(np.log10(np.maximum(in_flx[cand], 1e-30) / fm))
            best = cand[int(np.argmin(score))]
        pairs.append((int(best), int(j)))
        used_in.add(int(best))
    return pairs


# ----------------------------------------------------------------------------
def evaluate(pattern, truth_dir, nsigma, args):
    """Steps 1-8 pooled over every patch matching `pattern`."""
    files = sorted(glob.glob(pattern))
    n_input = n_rec = 0
    n_meas = 0
    dflux, dmag = [], []
    shapes = set()
    for rp in files:
        tp = os.path.join(truth_dir, SUFFIX.sub(".fits", os.path.basename(rp)))
        if not os.path.exists(tp):
            continue
        truth = fits.getdata(tp).astype(np.float64)
        recon = fits.getdata(rp).astype(np.float64)
        if truth.shape != recon.shape:
            continue
        shapes.add(truth.shape)
        ip, ifx = detect_and_measure(truth, nsigma, args.edge, args.box)
        mp, mfx = detect_and_measure(recon, nsigma, args.edge, args.box)
        pairs = match_catalogues(ip, ifx, mp, mfx, args.match_radius)
        n_input += len(ip); n_meas += len(mp); n_rec += len(pairs)
        for i, j in pairs:                                      # step 7
            dflux.append(mfx[j] - ifx[i])
            if ifx[i] > 0 and mfx[j] > 0:
                dmag.append(-2.5 * np.log10(mfx[j] / ifx[i]))
    dflux = np.asarray(dflux); dmag = np.asarray(dmag)
    comp = n_rec / n_input if n_input else np.nan               # step 8
    res = dict(nsigma=nsigma, n_input=n_input, n_meas=n_meas, n_rec=n_rec,
               completeness=comp,
               spurious=(n_meas - n_rec) / n_meas if n_meas else np.nan,
               flux_scatter=float(np.std(dflux)) if dflux.size else np.nan,
               flux_scatter_mad=(float(1.4826 * np.median(np.abs(
                   dflux - np.median(dflux)))) if dflux.size else np.nan),
               mag_scatter=float(np.std(dmag)) if dmag.size else np.nan,
               mag_scatter_mad=(float(1.4826 * np.median(np.abs(
                   dmag - np.median(dmag)))) if dmag.size else np.nan),
               flux_bias=float(np.median(dflux)) if dflux.size else np.nan,
               shapes=shapes)
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--recon", action="append", required=True,
                   help="glob of reconstruction FITS (repeatable)")
    p.add_argument("--label", action="append", default=None)
    p.add_argument("--truth-dir", default="patches/sharp/fits")
    p.add_argument("--nsigma", type=float, default=3.0,
                   help="step 2: detection threshold in sigma above sky")
    p.add_argument("--sweep", type=float, nargs="+", default=None,
                   help="sweep the threshold over these values and plot "
                        "completeness vs photometric error")
    p.add_argument("--box", type=int, default=3,
                   help="step 4: aperture / peak-suppression box (3 = 3x3)")
    p.add_argument("--match-radius", type=float, default=1.0,
                   help="step 5: matching radius in pixels")
    p.add_argument("--edge", type=int, default=1,
                   help="ignore peaks this close to the border (the 3x3 box "
                        "needs 1 px of margin)")
    p.add_argument("--out-dir", default="benchmark_out")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    labels = args.label or [f"run {i+1}" for i in range(len(args.recon))]
    if len(labels) != len(args.recon):
        raise SystemExit("give one --label per --recon")

    rows = []
    thresholds = args.sweep if args.sweep else [args.nsigma]
    for pat, lab in zip(args.recon, labels):
        print(f"\n=== {lab}   ({pat}) ===")
        first = True
        for ns in thresholds:
            r = evaluate(pat, args.truth_dir, ns, args)
            if first:
                sz = ", ".join(f"{h}x{w}" for h, w in sorted(r["shapes"]))
                print(f"  step 1: patch size {sz}")
                print(f"  {'thr':>5}{'N_input':>9}{'N_meas':>8}{'N_rec':>7}"
                      f"{'compl':>8}{'spur':>7}{'sig_flux':>11}"
                      f"{'sig_mag':>9}{'bias':>11}")
                first = False
            print(f"  {ns:5.1f}{r['n_input']:9d}{r['n_meas']:8d}"
                  f"{r['n_rec']:7d}{r['completeness']:8.1%}"
                  f"{r['spurious']:7.1%}{r['flux_scatter_mad']:11.3e}"
                  f"{r['mag_scatter_mad']:9.3f}{r['flux_bias']:11.3e}")
            r["method"] = lab
            r.pop("shapes")
            rows.append(r)

    if args.sweep:
        fig, ax = plt.subplots(1, 2, figsize=(13.5, 5.4))
        for lab in labels:
            rr = [r for r in rows if r["method"] == lab]
            sg = np.array([r["mag_scatter_mad"] for r in rr])
            cp = np.array([r["completeness"] for r in rr])
            ns = np.array([r["nsigma"] for r in rr])
            o = np.argsort(sg)
            ax[0].plot(sg[o], cp[o], "o-", ms=5, label=lab)
            ax[1].plot(ns, cp, "o-", ms=5, label=lab)
        ax[0].axhline(0.5, color="k", ls="--", lw=1, alpha=.6)
        ax[0].set_xlabel(r"photometric error  $\sigma_{\rm mag}$ (MAD)")
        ax[0].set_ylabel("completeness  $N_{\\rm rec}/N_{\\rm input}$")
        ax[0].set_title("step 7 vs step 8", fontsize=11)
        ax[0].set_ylim(-0.02, 1.02); ax[0].grid(alpha=.3); ax[0].legend(fontsize=9)
        ax[1].axhline(0.5, color="k", ls="--", lw=1, alpha=.6)
        ax[1].set_xlabel("detection threshold (sigma above sky)")
        ax[1].set_ylabel("completeness")
        ax[1].set_title("completeness vs threshold", fontsize=11)
        ax[1].set_ylim(-0.02, 1.02); ax[1].grid(alpha=.3); ax[1].legend(fontsize=9)
        fig.tight_layout()
        png = os.path.join(args.out_dir, "benchmark.png")
        fig.savefig(png, dpi=140); plt.close(fig)
        print(f"\nWrote {png}")

    csvp = os.path.join(args.out_dir, "benchmark.csv")
    with open(csvp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"Wrote {csvp}")


if __name__ == "__main__":
    main()
