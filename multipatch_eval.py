"""
multipatch_eval.py

Run the full deconvolution -> photometry pipeline across many patches and
aggregate the metrics, so a configuration is judged on the DISTRIBUTION over
the confusion-limited field rather than on a single (possibly unlucky) patch.

For each patch it runs pnp_deconvolve.pnp_pgd with the given dials, then
photometry_compare's detect/match/aperture-flux against the sharp truth, and
records completeness + spurious (at two match radii), position error, aperture
flux ratio, whole-patch flux ratio, RMSE, and negative-pixel fraction.

Outputs:
  * a per-patch CSV
  * a printed median +/- scatter summary
  * a summary figure (per-metric distributions across patches)

The model is loaded ONCE and reused, so this is far faster than invoking the
two scripts per patch. Defaults reproduce the tuned config
(4-step prox, constant sigma 9e-7, non-negativity).

Usage:
  python multipatch_eval.py --n-patches 10
  python multipatch_eval.py --patches "patches/blurry/fits/grid_000*_original.fits" \
      --prox-steps 4 --sigma-start 9e-7 --sigma-end 9e-7 --nonneg --match-radius 3.5
"""

import argparse
import csv
import glob
import os

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from astropy.io import fits

from flat_cnn_diffusion import AsinhProx
from pnp_deconvolve import PSFOperator, pnp_pgd, load_model, SeparationPenalty
from photometry_compare import detect, match, aper_flux


def eval_patch(blurry_path, sharp_path, op, prox, transform, args):
    y_np = fits.getdata(blurry_path).astype(np.float32) / args.flux_scale
    truth = fits.getdata(sharp_path).astype(np.float64)
    y = torch.from_numpy(y_np)[None, None].to(op.k.device)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    sep = (SeparationPenalty(args.sep_inner, args.sep_outer, args.sep_weight,
                             op.k.device) if args.sep_weight > 0 else None)
    x, _ = pnp_pgd(y, op, prox, transform, n_iters=args.iters,
                   step_scale=args.step_scale, sigma_start=args.sigma_start,
                   sigma_end=args.sigma_end, border_margin=args.border_margin,
                   verbose=False, sep_penalty=sep, nonneg=args.nonneg,
                   nonneg_floor=args.nonneg_floor, cool_iters=args.cool_iters,
                   data_loss=args.data_loss, accel=args.accel)
    xn = x[0, 0].cpu().numpy()

    t_xy, _ = detect(truth, args.nsigma, 5, args.border_margin)
    r_xy, _ = detect(xn, args.nsigma, 5, args.border_margin)
    n_t = max(len(t_xy), 1)

    def cs(radius):
        p = match(t_xy, r_xy, radius)
        return len(p) / n_t, (len(r_xy) - len(p)) / max(len(r_xy), 1), p

    comp, spur, pairs = cs(args.match_radius)
    comp2, spur2, _ = cs(args.match_radius + 1.0)   # looser-radius reference

    dist = np.array([d for _, _, d in pairs]) if pairs else np.array([np.nan])
    if pairs:
        mt = np.array([t_xy[ti] for ti, _, _ in pairs])
        tf = aper_flux(truth, mt, 3.0, 5.0, 8.0)
        rf = aper_flux(xn, mt, 3.0, 5.0, 8.0)
        good = (tf > 0) & np.isfinite(rf / tf)
        flux_ratio = float(np.median((rf / tf)[good])) if good.any() else np.nan
    else:
        flux_ratio = np.nan

    m = slice(args.border_margin, truth.shape[0] - args.border_margin)
    return {
        "n_truth": len(t_xy), "n_recon": len(r_xy),
        "completeness": comp, "spurious": spur,
        "completeness_loose": comp2, "spurious_loose": spur2,
        "pos_err_med": float(np.nanmedian(dist)),
        "flux_ratio_med": flux_ratio,
        "total_flux_ratio": float(xn[m, m].sum() / max(truth[m, m].sum(), 1e-30)),
        "rmse": float(np.sqrt(np.mean((xn - truth)[m, m] ** 2))),
        "neg_frac": float((xn < -1e-6).mean()),
    }


def main():
    p = argparse.ArgumentParser(description="Multi-patch deconvolution + "
                                            "photometry evaluation")
    p.add_argument("--ckpt", default="checkpoints/flat_cnn_stars_v2.pt")
    p.add_argument("--transform-json",
                   default="checkpoints/flat_cnn_stars_v2_transform.json")
    p.add_argument("--psf-file", default="psf_true.fits")
    p.add_argument("--flux-scale", type=float, default=21.69)
    p.add_argument("--patches", default=None,
                   help="glob for BLURRY patches (default: grid_*_original)")
    p.add_argument("--n-patches", type=int, default=10,
                   help="cap on number of patches (after globbing/sorting)")
    # dials (defaults = the tuned config)
    p.add_argument("--iters", type=int, default=300)
    p.add_argument("--step-scale", type=float, default=1.2)
    p.add_argument("--sigma-start", type=float, default=9e-7)
    p.add_argument("--sigma-end", type=float, default=9e-7)
    p.add_argument("--cool-iters", type=int, default=0,
                   help="warm-then-cool: anneal sigma_start->sigma_end over "
                        "the last N iters (freezes positions; use with --nonneg "
                        "and a low --sigma-end)")
    p.add_argument("--data-loss", choices=["l2", "l1"], default="l2",
                   help="l1 = detection mode (higher completeness, "
                        "uncalibrated flux); l2 = accurate flux")
    p.add_argument("--accel", choices=["none", "fista"], default="none",
                   help="fista = Nesterov acceleration (faster convergence on "
                        "ill-conditioned deconvolution)")
    p.add_argument("--prox-steps", type=int, default=4)
    p.add_argument("--prox-eta", type=float, default=0.0)
    p.add_argument("--nonneg", action="store_true", default=True)
    p.add_argument("--no-nonneg", dest="nonneg", action="store_false")
    p.add_argument("--nonneg-floor", type=float, default=0.0)
    p.add_argument("--sep-weight", type=float, default=0.0)
    p.add_argument("--sep-inner", type=float, default=1.0)
    p.add_argument("--sep-outer", type=float, default=3.0)
    p.add_argument("--border-margin", type=int, default=4)
    p.add_argument("--nsigma", type=float, default=5.0)
    p.add_argument("--match-radius", type=float, default=2.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default="multipatch_out")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    pat = args.patches or "patches/blurry/fits/grid_*_original.fits"
    blurry_files = sorted(glob.glob(pat))[:args.n_patches]
    if not blurry_files:
        raise SystemExit(f"no patches matched {pat}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, sched, transform, cfg = load_model(args.ckpt, args.transform_json, device)
    op = PSFOperator(fits.getdata(args.psf_file).astype(np.float64), device)
    prox = AsinhProx(model, sched, transform, n_steps=args.prox_steps,
                     eta=args.prox_eta)

    print(f"config: prox_steps={args.prox_steps} sigma=[{args.sigma_start:g},"
          f"{args.sigma_end:g}] cool_iters={args.cool_iters} "
          f"step={args.step_scale} nonneg={args.nonneg} "
          f"sep={args.sep_weight} match_radius={args.match_radius}")
    print(f"evaluating {len(blurry_files)} patches...\n")
    print(f"{'patch':<26}{'compl':>7}{'spur':>7}{'poserr':>7}{'fluxR':>7}{'RMSE':>10}",
          flush=True)

    rows = []
    for bf in blurry_files:
        name = os.path.basename(bf)
        sf = os.path.join("patches/sharp/fits", name)
        if not os.path.exists(sf):
            print(f"{name:<26} (no sharp partner, skipped)"); continue
        r = eval_patch(bf, sf, op, prox, transform, args)
        r["patch"] = name
        rows.append(r)
        print(f"{name:<26}{r['completeness']:6.1%}{r['spurious']:6.1%}"
              f"{r['pos_err_med']:7.2f}{r['flux_ratio_med']:7.2f}{r['rmse']:10.2e}",
              flush=True)

    if not rows:
        raise SystemExit("no patches evaluated")

    # aggregate
    keys = ["completeness", "spurious", "completeness_loose", "spurious_loose",
            "pos_err_med", "flux_ratio_med", "total_flux_ratio", "rmse", "neg_frac"]
    print(f"\n=== median over {len(rows)} patches (16-84 pct scatter) ===")
    agg = {}
    for k in keys:
        v = np.array([r[k] for r in rows], dtype=float)
        v = v[np.isfinite(v)]
        agg[k] = (np.median(v), np.percentile(v, 16), np.percentile(v, 84))
        # %g so small-magnitude metrics (RMSE ~1e-4, neg_frac) aren't
        # rounded to 0.000 by a fixed-decimal format
        print(f"  {k:20s} {agg[k][0]:10.4g}   [{agg[k][1]:.4g}, {agg[k][2]:.4g}]")
    print(f"\n  completeness at match_radius {args.match_radius}px: "
          f"{agg['completeness'][0]:.1%};  at "
          f"{args.match_radius+1.0}px: {agg['completeness_loose'][0]:.1%}")
    print(f"  spurious     at match_radius {args.match_radius}px: "
          f"{agg['spurious'][0]:.1%};  at "
          f"{args.match_radius+1.0}px: {agg['spurious_loose'][0]:.1%}")

    # CSV
    csv_path = os.path.join(args.out_dir, "multipatch_metrics.csv")
    with open(csv_path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["patch"] + keys)
        wr.writeheader()
        for r in rows:
            wr.writerow({kk: r[kk] for kk in ["patch"] + keys})

    # summary figure: distributions across patches
    panels = [("completeness", "completeness"), ("spurious", "spurious"),
              ("pos_err_med", "position error (px)"),
              ("flux_ratio_med", "median flux ratio"),
              ("total_flux_ratio", "total flux ratio"), ("rmse", "RMSE")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (k, lbl) in zip(axes.ravel(), panels):
        v = np.array([r[k] for r in rows], dtype=float)
        v = v[np.isfinite(v)]
        ax.hist(v, bins=min(12, len(v)), color="steelblue", alpha=0.8)
        ax.axvline(np.median(v), color="crimson", lw=2,
                   label=f"median {np.median(v):.3g}")
        ax.set_title(lbl, fontsize=10); ax.legend(fontsize=8)
    fig.suptitle(f"{len(rows)} patches | prox_steps={args.prox_steps} "
                 f"sigma={args.sigma_start:g} nonneg={args.nonneg} "
                 f"match_radius={args.match_radius}px", fontsize=11)
    fig.tight_layout()
    png = os.path.join(args.out_dir, "multipatch_summary.png")
    fig.savefig(png, dpi=125); plt.close(fig)
    print(f"\nwrote {csv_path}")
    print(f"wrote {png}")


if __name__ == "__main__":
    main()
