"""Score artificial-star runs: completeness and photometry against a catalogue
of KNOWN injected fluxes, pooled over seeds.

Unlike completeness_analysis.py, the input catalogue here is not detected from
the truth image -- it is the list of stars inject_make.py put there. So the
faint end is populated by construction and the completeness curve reaches 0,
which the truth-catalogue version structurally cannot do.

Detection uses a COMMON absolute flux cut taken from the injected truth patch,
so a sparse solver whose mostly-zero output collapses its own sigma-clipped
std is not handed a lower threshold than everyone else (see
completeness_analysis.detect).

Usage:
  python inject_score.py \
      --run inject/seed0/admm:ADMM --run inject/seed0/l1:FISTA-L1 \
      --seeds inject/seed0 inject/seed1 --out-dir inject/scored
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np
import torch
from astropy.io import fits
from astropy.stats import sigma_clipped_stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/alex/noir_ml/global/ml-decon/evaluation")
import completeness_analysis as CA
from red_pnp_deconvolve import TorchNorm
from inject_make import existing_peaks


def truth_stack(seed_dir, split="val"):
    norms = json.loads(open(os.path.join(seed_dir, "norm.json")).read())
    n = TorchNorm(norms["ideal"])
    a = np.load(os.path.join(seed_dir, f"{split}_ideal.npy"))
    return n.inverse(torch.from_numpy(a).float()).numpy()[:, 0]


def catalog(seed_dir):
    with open(os.path.join(seed_dir, "catalog.csv")) as fh:
        return [dict(patch=int(r["patch"]), x=float(r["x"]),
                     y=float(r["y"]), flux=float(r["flux"]))
                for r in csv.DictReader(fh)]


def score(recon_dir, seed_dirs, args):
    """Returns injected flux, recovered flux, detected flag, and the
    CHANCE-MATCH FLOOR.

    The floor is essential in a confusion-limited field. These reconstructions
    carry ~95-100 detections per 64x64 patch, so a match radius of 2.5 px
    covers enough of the frame that a star which was never injected still
    lands within 2.5 px of some detection ~22% of the time. Without measuring
    that, the faint end of the completeness curve reads ~0.40 where the true
    recovery is near zero, and every 50% crossing comes out too faint.

    It is measured by running the identical match against random positions
    drawn under the identical clear-pad constraint, with no star injected.
    """
    f_in, f_rec, found = [], [], []
    chance_hit = chance_tot = 0
    rng = np.random.default_rng(args.chance_seed)
    for sd in seed_dirs:
        truth = truth_stack(sd)
        cat = catalog(sd)
        sub = os.path.join(recon_dir.replace("{seed}", os.path.basename(sd)))
        files = sorted(glob.glob(os.path.join(sub, "*.fits")))
        if not files:
            raise SystemExit(f"no FITS in {sub}")
        by_patch = {}
        for c in cat:
            by_patch.setdefault(c["patch"], []).append(c)
        for i, fp in enumerate(files):
            if i not in by_patch:
                continue
            recon = fits.getdata(fp).astype(np.float64)
            _, tmed, tstd = sigma_clipped_stats(truth[i], sigma=3.0)
            thr = tmed + args.nsigma * tstd
            r_xy = CA.detect(recon, args.nsigma, args.box, args.edge, thresh=thr)
            xy = np.array([[c["x"], c["y"]] for c in by_patch[i]], float)
            fr = CA.aper_flux(recon, xy, args.aper, args.ann_in, args.ann_out)
            for j, c in enumerate(by_patch[i]):
                if len(r_xy):
                    d = np.hypot(r_xy[:, 0] - c["x"], r_xy[:, 1] - c["y"]).min()
                    hit = d <= args.match_radius
                else:
                    hit = False
                f_in.append(c["flux"]); f_rec.append(fr[j]); found.append(hit)

            # chance-match control: same match, same clear-pad, no star
            taken = existing_peaks(truth[i])
            placed = 0
            while placed < args.chance_trials:
                x = rng.uniform(args.edge, recon.shape[1] - args.edge)
                y = rng.uniform(args.edge, recon.shape[0] - args.edge)
                if len(taken) and np.hypot(taken[:, 0] - x,
                                           taken[:, 1] - y).min() < args.clear_pad:
                    continue
                placed += 1; chance_tot += 1
                if len(r_xy) and np.hypot(r_xy[:, 0] - x,
                                          r_xy[:, 1] - y).min() <= args.match_radius:
                    chance_hit += 1
    return (np.asarray(f_in), np.asarray(f_rec),
            np.asarray(found, dtype=bool),
            chance_hit / max(chance_tot, 1))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", required=True,
                   help="PATH:LABEL, where PATH may contain {seed} and points "
                        "at a directory of reconstruction FITS")
    p.add_argument("--seeds", nargs="+", required=True)
    p.add_argument("--nsigma", type=float, default=5.0)
    p.add_argument("--box", type=int, default=5)
    p.add_argument("--edge", type=int, default=6)
    p.add_argument("--match-radius", type=float, default=2.5)
    p.add_argument("--aper", type=float, default=3.0)
    p.add_argument("--ann-in", type=float, default=5.0)
    p.add_argument("--ann-out", type=float, default=8.0)
    p.add_argument("--nbins", type=int, default=10)
    p.add_argument("--chance-trials", type=int, default=200,
                   help="random no-star positions per patch used to measure "
                        "the chance-match floor (0 disables the correction)")
    p.add_argument("--clear-pad", type=float, default=2.5,
                   help="must match inject_make.py --clear-pad")
    p.add_argument("--chance-seed", type=int, default=99)
    p.add_argument("--zeropoint", type=float, default=0.0)
    p.add_argument("--out-dir", default="inject/scored")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    fig, ax = plt.subplots(1, 2, figsize=(14, 5.6))
    rows = []
    for spec in args.run:
        path, lab = spec.rsplit(":", 1)
        f_in, f_rec, found, floor = score(path, args.seeds, args)
        cen, comp_raw, err, n = CA.completeness_curve(f_in, found, args.nbins)
        # Correct for chance coincidence: of the (1 - floor) of positions not
        # matched by luck, what fraction was genuinely recovered.
        comp = np.clip((comp_raw - floor) / max(1.0 - floor, 1e-9), 0.0, 1.0)
        lim = CA.fifty_percent_limit(cen, comp)
        lim_raw = CA.fifty_percent_limit(cen, comp_raw)
        maglim = (-2.5 * np.log10(lim) + args.zeropoint
                  if np.isfinite(lim) else np.nan)
        maglim_raw = (-2.5 * np.log10(lim_raw) + args.zeropoint
                      if np.isfinite(lim_raw) else np.nan)
        print(f"[{lab}]  {len(f_in)} injected stars")
        print(f"    chance-match floor {floor:.1%}")
        print(f"    overall completeness {found.mean():.1%} raw, "
              f"{max(found.mean() - floor, 0) / max(1 - floor, 1e-9):.1%} corrected")
        print(f"    50% limit: flux {lim:.4e}  (instr. mag {maglim:.3f})"
              f"   [uncorrected would read {maglim_raw:.3f}]")

        xc = -2.5 * np.log10(cen) + args.zeropoint
        tag = (f"50% @ {maglim:.2f} mag" if np.isfinite(maglim)
               else "no 50% crossing")
        ax[0].errorbar(xc, comp, yerr=err, marker="o", ms=4, lw=1.4,
                       capsize=2, label=f"{lab}  ({tag})")
        col = ax[0].lines[-1].get_color()
        ax[0].plot(xc, comp_raw, ":", lw=1.1, alpha=0.55, color=col)
        ax[0].axhline(floor, ls="-.", lw=0.9, alpha=0.4, color=col)
        if np.isfinite(maglim):
            ax[0].axvline(maglim, ls=":", lw=1, alpha=0.5, color=col)

        ok = np.isfinite(f_in) & (f_in > 0) & np.isfinite(f_rec) & (f_rec > 0) & found
        ax[1].plot(f_in[ok], (f_rec / f_in)[ok], ".", ms=3, alpha=0.35,
                   color=col, label=f"{lab} (recovered)")
        e = np.geomspace(f_in.min(), f_in.max(), args.nbins + 1)
        bc, bm = [], []
        for a, b in zip(e[:-1], e[1:]):
            m = ok & (f_in >= a) & (f_in < b)
            if m.sum() >= 3:
                bc.append(np.sqrt(a * b))
                bm.append(np.median((f_rec / f_in)[m]))
        ax[1].plot(bc, bm, "-", lw=2.2, color=col)
        for i in range(len(cen)):
            rows.append(dict(method=lab, flux=cen[i], completeness=comp[i],
                             completeness_raw=comp_raw[i], chance_floor=floor,
                             err=err[i], n=n[i], limit50=lim, maglim=maglim))

    ax[0].axhline(0.5, color="k", ls="--", lw=1, alpha=0.6)
    ax[0].invert_xaxis()
    ax[0].set_ylim(-0.02, 1.02)
    ax[0].set_xlabel(f"injected instrumental magnitude (ZP={args.zeropoint:g})")
    ax[0].set_ylabel("completeness")
    ax[0].set_title("Artificial-star completeness\n"
                    "(solid = corrected for chance matches; dotted = raw; "
                    "dash-dot = chance floor)", fontsize=10)
    ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)

    ax[1].axhline(1.0, color="k", ls="--", lw=1, alpha=0.6)
    ax[1].set_xscale("log"); ax[1].set_yscale("log")
    ax[1].set_ylim(0.05, 20)
    ax[1].set_xlabel("injected flux")
    ax[1].set_ylabel("recovered / injected flux")
    ax[1].set_title("Photometric ratio vs injected flux\n"
                    "(thick line = binned median; >1 = over-measured)",
                    fontsize=10)
    ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)

    fig.tight_layout()
    png = os.path.join(args.out_dir, "injection_completeness.png")
    fig.savefig(png, dpi=140); plt.close(fig)
    with open(os.path.join(args.out_dir, "injection.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["method", "flux", "completeness",
                                           "completeness_raw", "chance_floor",
                                           "err", "n", "limit50", "maglim"])
        w.writeheader(); w.writerows(rows)
    print(f"\nWrote {png}")


if __name__ == "__main__":
    main()
