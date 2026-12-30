"""
inject_final.py

Artificial-star completeness for the final_out solvers (conditional sampler,
ADMM, RED) on the m31bK50 .npy pipeline.

Why this exists
---------------
Every completeness number we have so far is measured against a truth catalogue
built by PEAK-FINDING on the truth image. That imposes a selection no amount
of threshold-lowering removes: a star only enters the sample if it was already
a clean local maximum, so the catalogue saturates (~2000 sources whether the
truth threshold is 5.0 or 1.5 sigma) and the sample contains none of the stars
that are hard for the reason that actually matters -- they sit on top of a
brighter neighbour. Against a published artificial-star curve that is a
systematic advantage on our side.

Injection removes it: we add stars of KNOWN flux at RANDOM positions, including
positions already occupied, and ask what fraction come back.

injection_completeness.py does this for the OLD pipeline (patches/sharp/fits,
psf_true.fits, flux_scale 21.075, checkpoints_cond_diffusion). None of that
matches final_out, hence a separate script rather than new flags.

Four things that are easy to get wrong
--------------------------------------
1. ADD to the observation; do not re-simulate it.
       b_inj = b + A(delta)          <- keeps the real noise realisation
       b_inj = A(truth + delta)      <- WRONG: noiseless, completeness inflates
   The whole point is to measure recovery against the real noise and the real
   confusion background.

2. RE-NORMALISE the conditioning input. The model is conditioned on the
   NORMALISED observation y_z, not on b. Inject into b and forget to recompute
   y_z = onorm.forward(b_inj) and the model is being told about an image that
   no longer exists -- it will happily reconstruct the un-injected field and
   every injected star reads as a miss.

3. EXCLUDE pre-existing detections. A detection landing within match_radius of
   an injected position may be a real star that was already there; counting it
   is a free hit, and at this source density (~125 per 64x64 patch, ~78% of the
   area within 2.5px of a real star) it is not a small effect. So we detect on
   the BASELINE reconstruction (no injection) once, and a candidate only counts
   if it is not already matched by a baseline detection.

4. INJECT IN THE SHARP DOMAIN, blur with the same PSF the solver assumes. A
   delta of amplitude f in the sharp image has total flux f, so injected flux
   is directly comparable to the aperture fluxes measured elsewhere.

Cost
----
One solver run per realisation, on the whole batch. Injecting a few stars per
patch keeps the crowding realistic but needs many realisations for statistics;
--n-inject 12 over 16 patches is ~192 stars per run.

Usage:
  python inject_final.py --methods sampler --n-real 10 --n-inject 12
  python inject_final.py --methods sampler,ADMM --n-real 10 --out-dir inject_out
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from astropy.stats import sigma_clipped_stats
from photutils.detection import find_peaks
from photutils.centroids import centroid_com
from photutils.aperture import (CircularAperture, CircularAnnulus,
                                aperture_photometry)

from red_pnp_deconvolve import (TorchNorm, load_checkpoint, load_kernel,
                                gaussian_kernel, make_otf, parse_indices,
                                red_denoise)
from admm_diffusion_deconvolve import sigma_of_t, diffusion_denoise
from cond_sample_npy import sample
from train_conditional_diffusion import cosine_alpha_bar


# ---------------------------------------------------------------------------
# detection / photometry  (same measurement as completeness_analysis.py)
# ---------------------------------------------------------------------------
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
    order = np.argsort(cen)[::-1]
    c, p = cen[order], comp[order]
    for i in range(len(c) - 1):
        if p[i] >= 0.5 >= p[i + 1]:
            lc0, lc1 = np.log10(c[i]), np.log10(c[i + 1])
            t = (0.5 - p[i]) / (p[i + 1] - p[i] + 1e-12)
            return 10 ** (lc0 + t * (lc1 - lc0))
    return np.nan


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default="/home/alex/noir_ml/global/ml-decon/"
                                     "checkpoints_cond_diffusion_npy/best.pt")
    p.add_argument("--data-dir", type=Path,
                   default=Path("/home/alex/noir_ml/global/ml-decon/data/m31bK50"))
    p.add_argument("--split", choices=["val", "train"], default="val")
    p.add_argument("--indices", default="0:16")
    p.add_argument("--psf-file", default="psf_50_true.fits")
    p.add_argument("--psf-sigma", type=float, default=None)
    p.add_argument("--methods", default="sampler",
                   help="comma-separated: sampler,ADMM,RED-sharp,RED-phot")
    p.add_argument("--n-real", type=int, default=10,
                   help="realisations (= solver runs per method)")
    p.add_argument("--n-inject", type=int, default=12,
                   help="stars injected per patch per realisation. Keep well "
                        "below the ~125 already present so the crowding is "
                        "not materially changed by the test itself.")
    p.add_argument("--fmin", type=float, default=0.02)
    p.add_argument("--fmax", type=float, default=5.0)
    p.add_argument("--nsigma", type=float, default=5.0)
    p.add_argument("--match-radius", type=float, default=2.5)
    p.add_argument("--edge", type=int, default=6)
    p.add_argument("--box", type=int, default=5)
    p.add_argument("--aper", type=float, default=3.0)
    p.add_argument("--ann-in", type=float, default=5.0)
    p.add_argument("--ann-out", type=float, default=8.0)
    p.add_argument("--nbins", type=int, default=12)
    p.add_argument("--zeropoint", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=Path, default=Path("inject_out"))
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    model, T, ck = load_checkpoint(args.ckpt, dev)
    ab = cosine_alpha_bar(T).to(dev)
    sigmas = sigma_of_t(ab)
    nrm = ck["dataset_norm"] or json.loads(
        (args.data_dir / "norm.json").read_text())
    onorm, inorm = TorchNorm(nrm["observed"]), TorchNorm(nrm["ideal"])
    has_null = float(ck.get("p_uncond") or 0) > 0

    obs = np.load(args.data_dir / f"{args.split}_observed.npy")
    idx = parse_indices(args.indices, len(obs))
    b = onorm.inverse(torch.from_numpy(obs[idx]).double().to(dev))
    B, _, H, W = b.shape

    kernel = (gaussian_kernel(args.psf_sigma) if args.psf_sigma is not None
              else load_kernel(args.psf_file))
    K = make_otf(kernel, (H, W), dev)
    K2 = (K.conj() * K).real
    A = lambda u: torch.fft.irfft2(torch.fft.rfft2(u) * K, s=(H, W))
    AT = lambda u: torch.fft.irfft2(torch.fft.rfft2(u) * K.conj(), s=(H, W))

    # ---- solvers. Hyperparameters mirror final_photometry.py; if they are
    # retuned there they must be retuned here, or the injection limit will
    # describe a configuration that no longer exists. ----
    @torch.no_grad()
    def run_red(bb, yz, lam, iters, ns, t0, t1):
        g = torch.Generator(device=dev).manual_seed(args.seed)
        Kb_ = K.conj() * torch.fft.rfft2(bb)          # noqa: F841 (parity)
        step = 1.0 / (float(K2.max()) + lam)
        sch = np.geomspace(max(t0, 1), max(t1, 1), iters).astype(int)
        x = bb.clone()
        for i in range(iters):
            Dx = red_denoise(model, x, yz, int(sch[i]), ab, inorm, n_steps=ns,
                             has_null=has_null, generator=g, clamp=(0., 1.))
            x = (x - step * (AT(A(x) - bb) + lam * (x - Dx))).clamp(min=0.)
        return x

    @torch.no_grad()
    def run_admm(bb, yz, iters, ns, rho0, rscale, lam, t_min):
        g = torch.Generator(device=dev).manual_seed(args.seed)
        Kb_ = K.conj() * torch.fft.rfft2(bb)
        x = bb.clone(); z = bb.clone(); u = torch.zeros_like(bb); rho = rho0
        for _ in range(iters):
            x = torch.fft.irfft2((Kb_ + rho * torch.fft.rfft2(z - u))
                                 / (K2 + rho), s=(H, W))
            sig = float(np.sqrt(max(lam, 1e-12) / max(rho, 1e-12)))
            z, _ = diffusion_denoise(model, x + u, yz, sig, ns, ab, sigmas,
                                     inorm, t_max=75, t_min=t_min,
                                     has_null=has_null, generator=g)
            u = u + x - z
            rho *= rscale
        return z

    @torch.no_grad()
    def run_sampler(bb, yz):
        g = torch.Generator(device=dev).manual_seed(args.seed)
        return inorm.inverse(sample(model, yz, ab, 250, 1.0, 1.0, has_null, g,
                                    clamp=(0., 1.)))

    def solve(name, bb, yz):
        if name == "sampler":
            return run_sampler(bb, yz)
        if name == "ADMM":
            return run_admm(bb, yz, 30, 16, 3.0, 1.15, 0.01, 10)
        if name == "RED-sharp":
            return run_red(bb, yz, 0.3, 150, 4, 60, 3)
        if name == "RED-phot":
            return run_red(bb, yz, 0.3, 100, 4, 60, 3)
        raise SystemExit(f"unknown method {name}")

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    rng = np.random.default_rng(args.seed)
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.6))
    rows = []

    for mi, meth in enumerate(methods):
        print(f"\n=== {meth} ===", flush=True)
        # ---- baseline: solve the un-injected field once, so pre-existing
        # detections can be excluded (point 3 in the docstring) ----
        y_z = onorm.forward(b)
        base = solve(meth, b, y_z).cpu().numpy()[:, 0]
        base_xy = [detect(base[i], args.nsigma, args.box, args.edge)
                   for i in range(B)]
        print(f"  baseline: {sum(len(v) for v in base_xy)} detections",
              flush=True)

        f_in, f_rec, found = [], [], []
        for r in range(args.n_real):
            # ---- build the injected field ----
            delta = torch.zeros_like(b)
            pos, flx = [], []
            for i in range(B):
                xs = rng.uniform(args.edge, W - args.edge, args.n_inject)
                ys = rng.uniform(args.edge, H - args.edge, args.n_inject)
                fs = 10 ** rng.uniform(np.log10(args.fmin),
                                       np.log10(args.fmax), args.n_inject)
                for x0, y0, f0 in zip(xs, ys, fs):
                    # bilinear splat so the injected position is sub-pixel,
                    # matching how real stars fall between pixel centres
                    ix, iy = int(x0), int(y0)
                    dx, dy = x0 - ix, y0 - iy
                    for jj, ii, wgt in ((iy, ix, (1 - dx) * (1 - dy)),
                                        (iy, ix + 1, dx * (1 - dy)),
                                        (iy + 1, ix, (1 - dx) * dy),
                                        (iy + 1, ix + 1, dx * dy)):
                        if 0 <= jj < H and 0 <= ii < W:
                            delta[i, 0, jj, ii] += f0 * wgt
                pos.append(np.stack([xs, ys], axis=1)); flx.append(fs)

            b_inj = b + A(delta)                    # point 1
            y_inj = onorm.forward(b_inj)            # point 2
            x_inj = solve(meth, b_inj, y_inj).cpu().numpy()[:, 0]

            for i in range(B):
                det = detect(x_inj[i], args.nsigma, args.box, args.edge)
                fr = aper_flux(x_inj[i], pos[i], args.aper, args.ann_in,
                               args.ann_out)
                for k, (px, py) in enumerate(pos[i]):
                    hit = False
                    if len(det):
                        d = np.hypot(det[:, 0] - px, det[:, 1] - py)
                        j = int(np.argmin(d))
                        if d[j] <= args.match_radius:
                            # point 3: was this detection already there?
                            pre = False
                            if len(base_xy[i]):
                                db = np.hypot(base_xy[i][:, 0] - det[j, 0],
                                              base_xy[i][:, 1] - det[j, 1])
                                pre = bool(db.min() <= args.match_radius)
                            hit = not pre
                    f_in.append(flx[i][k]); f_rec.append(fr[k]); found.append(hit)
            print(f"  realisation {r + 1}/{args.n_real}: "
                  f"{len(f_in)} injected so far, "
                  f"{100 * np.mean(found):.1f}% recovered", flush=True)

        f_in = np.asarray(f_in); f_rec = np.asarray(f_rec)
        found = np.asarray(found, dtype=bool)

        edges = np.geomspace(args.fmin, args.fmax, args.nbins + 1)
        cen, comp, err = [], [], []
        for a_, b_ in zip(edges[:-1], edges[1:]):
            m = (f_in >= a_) & (f_in < b_)
            if m.sum() < 5:
                continue
            pr = found[m].mean()
            cen.append(np.sqrt(a_ * b_)); comp.append(pr)
            err.append(np.sqrt(max(pr * (1 - pr), 1e-9) / m.sum()))
        cen = np.asarray(cen); comp = np.asarray(comp); err = np.asarray(err)
        lim = fifty_percent_limit(cen, comp)
        maglim = (-2.5 * np.log10(lim) + args.zeropoint
                  if np.isfinite(lim) else np.nan)
        print(f"  overall {found.mean():.1%};  50% limit flux {lim:.4e} "
              f"(mag {maglim:.3f})")

        mag = -2.5 * np.log10(cen) + args.zeropoint
        tag = (f"50% @ {maglim:.2f} mag" if np.isfinite(maglim)
               else "no 50% crossing")
        ax[0].errorbar(mag, comp, yerr=err, marker="o", ms=4, lw=1.4,
                       capsize=2, label=f"{meth}  ({tag})")
        col = ax[0].lines[-1].get_color()
        ok = np.isfinite(f_rec) & (f_rec > 0) & found
        ax[1].plot(f_in[ok], f_rec[ok] / f_in[ok], ".", ms=3, alpha=0.35,
                   color=col, label=meth)
        for i in range(len(cen)):
            rows.append(dict(method=meth, flux=cen[i], completeness=comp[i],
                             err=err[i], limit50=lim, maglim=maglim))

    ax[0].axhline(0.5, color="k", ls="--", lw=1, alpha=0.6)
    ax[0].invert_xaxis()
    ax[0].set_ylim(-0.02, 1.02)
    ax[0].set_xlabel(f"injected instrumental magnitude (ZP={args.zeropoint:g})")
    ax[0].set_ylabel("completeness")
    ax[0].set_title("Artificial-star completeness\n"
                    "(injected at random positions, pre-existing detections "
                    "excluded)", fontsize=10)
    ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)

    ax[1].axhline(1.0, color="k", ls="--", lw=1, alpha=0.6)
    ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_ylim(0.1, 10)
    ax[1].set_xlabel("injected flux")
    ax[1].set_ylabel("recovered / injected flux")
    ax[1].set_title("Photometric ratio for recovered injections", fontsize=10)
    ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)

    fig.tight_layout()
    png = args.out_dir / "injection_completeness.png"
    fig.savefig(png, dpi=140); plt.close(fig)
    with open(args.out_dir / "injection_completeness.csv", "w",
              newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["method", "flux", "completeness",
                                           "err", "limit50", "maglim"])
        w.writeheader(); w.writerows(rows)
    print(f"\nWrote {png}")


if __name__ == "__main__":
    main()
