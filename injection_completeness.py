"""
injection_completeness.py

Completeness and photometric bias by ARTIFICIAL SOURCE INJECTION -- the
standard way to measure a detection limit, and the version that actually
answers "at what faint magnitude does completeness drop below 50%?".

Why injection rather than the truth catalogue
---------------------------------------------
Building the input list by detecting sources in the truth image imposes a
selection: nothing fainter than the truth detection threshold is ever in the
sample, so completeness is measured only over sources that are already easy,
and the curve cannot reach 50%. (Measured: the faintest such bin still sat at
77% completeness.) Injecting sources of KNOWN flux, spanning from bright down
to well below the noise, removes that bias.

Procedure per realisation
-------------------------
  1. take a real sharp patch (so injected sources sit in a realistically
     crowded field -- confusion is part of what we are measuring)
  2. inject N delta-function sources at random positions, with fluxes drawn
     log-uniformly over [--fmin, --fmax]
  3. blur with the PSF and scale by --flux-scale  ->  synthetic observation
  4. run the reconstruction method on it
  5. a source counts as RECOVERED if a detection lands within
     --match-radius of the injected position
  6. its recovered flux is measured by FORCED aperture photometry at the
     INJECTED position (so centroid error does not contaminate the flux)

Outputs: completeness vs injected flux (with the 50% crossing), and
recovered-minus-injected flux vs injected flux.

Usage:
  python injection_completeness.py --method cond --n-real 12 --n-inject 40
  python injection_completeness.py --method anchor --anchor-lam 0.1
"""

import argparse
import csv
import glob
import os

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from scipy.signal import fftconvolve
from photutils.detection import find_peaks
from photutils.centroids import centroid_com
from photutils.aperture import CircularAperture, CircularAnnulus, aperture_photometry


def detect(img, nsigma=5.0, box=5, edge=4):
    _, med, std = sigma_clipped_stats(img, sigma=3.0)
    tbl = find_peaks(img, threshold=med + nsigma * std, box_size=box)
    if tbl is None or len(tbl) == 0:
        return np.empty((0, 2))
    H, W = img.shape
    r = box // 2
    out = []
    for row in tbl:
        x0, y0 = int(row["x_peak"]), int(row["y_peak"])
        if x0 < edge or x0 >= W - edge or y0 < edge or y0 >= H - edge:
            continue
        sub = np.clip(img[y0 - r:y0 + r + 1, x0 - r:x0 + r + 1] - med, 0, None)
        if sub.sum() <= 0:
            out.append((x0, y0)); continue
        cx, cy = centroid_com(sub)
        out.append((x0 - r + cx, y0 - r + cy))
    return np.asarray(out, dtype=float)


def aper_flux(img, xy, r=3.0, r_in=5.0, r_out=8.0):
    if len(xy) == 0:
        return np.array([])
    ap = CircularAperture(xy, r=r)
    an = CircularAnnulus(xy, r_in=r_in, r_out=r_out)
    phot = aperture_photometry(img, ap)
    bkg = []
    for m in an.to_mask(method="center"):
        v = m.multiply(img)
        v = v[m.data > 0] if v is not None else np.array([])
        bkg.append(np.median(v) if len(v) else 0.0)
    return np.asarray(phot["aperture_sum"]) - np.asarray(bkg) * ap.area


def fifty_percent_limit(cen, comp):
    if len(cen) < 2:
        return np.nan
    o = np.argsort(cen)[::-1]
    c, p = cen[o], comp[o]
    for i in range(len(c) - 1):
        if p[i] >= 0.5 >= p[i + 1]:
            l0, l1 = np.log10(c[i]), np.log10(c[i + 1])
            t = (0.5 - p[i]) / (p[i + 1] - p[i] + 1e-12)
            return 10 ** (l0 + t * (l1 - l0))
    return np.nan


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sharp-dir", default="patches/sharp/fits")
    p.add_argument("--psf-file", default="psf_true.fits")
    p.add_argument("--flux-scale", type=float, default=21.075)
    p.add_argument("--method", default="cond", choices=["cond", "anchor"])
    p.add_argument("--cond-ckpt", default="checkpoints_cond_diffusion/best.pt")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--guidance", type=float, default=1.5)
    p.add_argument("--anchor-lam", type=float, default=0.1)
    p.add_argument("--n-real", type=int, default=12,
                   help="number of patches (realisations) to inject into")
    p.add_argument("--n-inject", type=int, default=40,
                   help="sources injected per patch")
    p.add_argument("--fmin", type=float, default=2e-6,
                   help="faintest injected flux (below the noise on purpose)")
    p.add_argument("--fmax", type=float, default=5e-3)
    p.add_argument("--nbins", type=int, default=12)
    p.add_argument("--nsigma", type=float, default=5.0)
    p.add_argument("--match-radius", type=float, default=2.5)
    p.add_argument("--edge", type=int, default=6)
    p.add_argument("--clear-pad", type=float, default=1.5,
                   help="inject only this far BEYOND the match radius from "
                        "any baseline detection, so 'new detection' is "
                        "unambiguous in a crowded field")
    p.add_argument("--zeropoint", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default="injection_out")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    from cond_denoiser import ConditionalDenoiser
    d = ConditionalDenoiser(args.cond_ckpt)
    k = fits.getdata(args.psf_file).astype(np.float64); k = k / k.sum()
    if args.method == "anchor":
        from graikos_deconvolve import anchor_solve

    files = sorted(glob.glob(os.path.join(args.sharp_dir,
                                          "grid_*_original.fits")))[:args.n_real]
    print(f"method={args.method}  {len(files)} realisations x "
          f"{args.n_inject} injected sources")
    f_inj, f_rec, found = [], [], []

    for n, fp in enumerate(files):
        sharp = fits.getdata(fp).astype(np.float64)
        H, W = sharp.shape
        def reconstruct(field, tag):
            y_obs = fftconvolve(field, k, mode="same") * args.flux_scale
            if args.method == "cond":
                return d.sample(y_obs, steps=args.steps,
                                guidance=args.guidance, seed=args.seed + n)
            c = d.sample(y_obs, steps=args.steps, guidance=args.guidance,
                         seed=args.seed + n)
            r = anchor_solve(y_obs / args.flux_scale, k, c, args.anchor_lam)
            return np.clip(r, 0, None)

        # The field already holds ~160 real sources, so ~78% of a 64x64 patch
        # lies within the match radius of one. Two failure modes follow, and
        # BOTH must be avoided:
        #   * score "recovered" whenever any detection is nearby -> measures
        #     chance coincidence (gave a 91% floor at sub-noise fluxes);
        #   * demand a NEW detection but inject anywhere -> a source landing
        #     on an existing one can never be scored recovered (gave 29%).
        # Fix: reconstruct the un-injected field FIRST, then inject only into
        # positions that are CLEAN in that baseline. The "new detection" test
        # is then unambiguous.
        base = reconstruct(sharp, "base")
        b_xy = detect(base, args.nsigma, 5, args.edge)

        keep_r = args.match_radius + args.clear_pad
        xs, ys, fl = [], [], []
        tries = 0
        while len(xs) < args.n_inject and tries < args.n_inject * 400:
            tries += 1
            cx = int(rng.integers(args.edge, W - args.edge))
            cy = int(rng.integers(args.edge, H - args.edge))
            if len(b_xy) and np.hypot(b_xy[:, 0] - cx,
                                      b_xy[:, 1] - cy).min() < keep_r:
                continue
            if xs and np.hypot(np.array(xs) - cx,
                               np.array(ys) - cy).min() < keep_r:
                continue                       # keep injections apart too
            xs.append(cx); ys.append(cy)
            fl.append(10 ** rng.uniform(np.log10(args.fmin),
                                        np.log10(args.fmax)))
        xs = np.array(xs); ys = np.array(ys); fl = np.array(fl)
        if len(xs) == 0:
            print(f"  [{n+1}] no clean positions, skipping"); continue
        inj = sharp.copy()
        for x, y, f in zip(xs, ys, fl):
            inj[y, x] += f
        rec = reconstruct(inj, "inj")
        r_xy = detect(rec, args.nsigma, 5, args.edge)
        inj_xy = np.stack([xs, ys], axis=1).astype(float)
        fr = aper_flux(rec, inj_xy)
        fb = aper_flux(base, inj_xy)          # flux already there without us
        for i in range(len(xs)):
            near_new = (np.hypot(r_xy[:, 0] - xs[i],
                                 r_xy[:, 1] - ys[i]).min()
                        if len(r_xy) else 1e9) <= args.match_radius
            near_old = (np.hypot(b_xy[:, 0] - xs[i],
                                 b_xy[:, 1] - ys[i]).min()
                        if len(b_xy) else 1e9) <= args.match_radius
            f_inj.append(fl[i])
            # recovered flux = the EXCESS over the un-injected reconstruction
            f_rec.append(fr[i] - fb[i])
            found.append(bool(near_new and not near_old))
        print(f"  [{n+1}/{len(files)}] {os.path.basename(fp)}  "
              f"{len(xs)} clean sites, recovered "
              f"{np.mean(found[-len(xs):]):.0%}", flush=True)

    f_inj = np.asarray(f_inj); f_rec = np.asarray(f_rec)
    found = np.asarray(found, dtype=bool)
    print(f"\npooled {len(f_inj)} injected sources; overall "
          f"{found.mean():.1%} recovered")

    # --- completeness curve ---
    edges = np.geomspace(args.fmin, args.fmax, args.nbins + 1)
    cen, comp, err, cnt = [], [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (f_inj >= a) & (f_inj < b)
        if m.sum() < 3:
            continue
        pr = found[m].mean()
        cen.append(np.sqrt(a * b)); comp.append(pr); cnt.append(int(m.sum()))
        err.append(np.sqrt(max(pr * (1 - pr), 1e-9) / m.sum()))
    cen = np.asarray(cen); comp = np.asarray(comp); err = np.asarray(err)
    lim = fifty_percent_limit(cen, comp)
    maglim = -2.5 * np.log10(lim) + args.zeropoint if np.isfinite(lim) else np.nan
    print(f"50% COMPLETENESS LIMIT: flux {lim:.4e}   instr. mag {maglim:.3f}")

    fig, ax = plt.subplots(1, 2, figsize=(14, 5.6))
    ax[0].errorbar(cen, comp, yerr=err, marker="o", ms=5, lw=1.6, capsize=3,
                   color="C0")
    ax[0].axhline(0.5, color="k", ls="--", lw=1)
    if np.isfinite(lim):
        ax[0].axvline(lim, color="crimson", ls=":", lw=1.6,
                      label=f"50% limit = {lim:.2e}")
        ax[0].legend(fontsize=9)
    ax[0].set_xscale("log"); ax[0].set_ylim(-0.02, 1.02)
    ax[0].set_xlabel("injected flux"); ax[0].set_ylabel("completeness")
    ax[0].set_title(f"Completeness vs injected flux ({args.method})",
                    fontsize=11)
    ax[0].grid(alpha=0.3)

    ok = found & np.isfinite(f_rec)
    ax[1].plot(f_inj[ok], (f_rec - f_inj)[ok], ".", ms=3, alpha=0.3)
    bc, bm, bs = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = ok & (f_inj >= a) & (f_inj < b)
        if m.sum() >= 3:
            bc.append(np.sqrt(a * b))
            bm.append(np.median((f_rec - f_inj)[m]))
            bs.append(np.std((f_rec - f_inj)[m]))
    ax[1].errorbar(bc, bm, yerr=bs, color="C3", lw=2.2, capsize=3,
                   label="binned median +/- sd")
    ax[1].axhline(0, color="k", ls="--", lw=1)
    ax[1].set_xscale("log"); ax[1].set_xlabel("injected flux")
    ax[1].set_ylabel("recovered - injected flux")
    ax[1].set_title("Photometric residual vs injected flux", fontsize=11)
    ax[1].legend(fontsize=9); ax[1].grid(alpha=0.3)
    fig.tight_layout()
    png = os.path.join(args.out_dir, f"injection_{args.method}.png")
    fig.savefig(png, dpi=140); plt.close(fig)

    with open(os.path.join(args.out_dir, f"injection_{args.method}.csv"),
              "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["flux_bin", "completeness", "err", "n",
                    "limit50", "maglim"])
        for i in range(len(cen)):
            w.writerow([cen[i], comp[i], err[i], cnt[i], lim, maglim])
    print(f"Wrote {png}")


if __name__ == "__main__":
    main()
