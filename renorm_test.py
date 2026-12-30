"""
renorm_test.py

Test post-prox renormalization: after every diffusion-prox call, restore the
dynamic range the denoiser removed. The prox returns the posterior mean,
which is provably lower-variance than the truth (measured: 0.43x range at
t=80, correlation 0.967 -- i.e. the structure survives, the amplitude does
not). In the PnP loop the data term then compensates by pushing flux into
the pixels around each bright source == the blobbing.

Modes:
  none      baseline, no correction
  flux      scale so sum(out) == sum(in)          (photometrically natural)
  std       scale so std(out) == std(in)
  max       scale so max(out) == max(in)          (peak-driven)
  minmax    affine map so BOTH min and max match  (the literal "stretch")
  pct       scale so the 99.9th percentile matches (robust version of max)
  lsq       least-squares gain: argmin_a ||a*out - in||   (optimal pure gain)
"""

import argparse
import numpy as np
import torch
from astropy.io import fits

from flat_cnn_diffusion import AsinhProx
from pnp_deconvolve import PSFOperator, pnp_pgd, load_model
from photometry_compare import detect, match
from denoise_probe import concentration


class RenormProx:
    """Wraps AsinhProx and restores dynamic range after each call."""

    def __init__(self, prox, mode="none"):
        self.p = prox
        self.mode = mode
        self.schedule = prox.schedule          # pnp_pgd reads these
        self.transform = prox.transform

    def __call__(self, x_flux, sigma_flux):
        out = self.p(x_flux, sigma_flux)
        m = self.mode
        if m == "none":
            return out
        xi = x_flux
        eps = 1e-30
        if m == "flux":
            s = xi.sum() / (out.sum() + eps)
            return out * s
        if m == "std":
            s = xi.std() / (out.std() + eps)
            return (out - out.mean()) * s + xi.mean()
        if m == "max":
            s = xi.max() / (out.max() + eps)
            return out * s
        if m == "minmax":
            o0, o1 = out.min(), out.max()
            i0, i1 = xi.min(), xi.max()
            return (out - o0) * ((i1 - i0) / (o1 - o0 + eps)) + i0
        if m == "pct":
            q_i = torch.quantile(xi.flatten(), 0.999)
            q_o = torch.quantile(out.flatten(), 0.999)
            return out * (q_i / (q_o + eps))
        if m == "lsq":
            a = (out * xi).sum() / ((out * out).sum() + eps)
            return out * a
        raise ValueError(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="patches/blurry/fits/grid_00002_original.fits")
    ap.add_argument("--truth", default="patches/sharp/fits/grid_00002_original.fits")
    ap.add_argument("--psf-file", default="psf_true.fits")
    ap.add_argument("--flux-scale", type=float, default=21.69)
    ap.add_argument("--ckpt", default="checkpoints/flat_cnn_stars_v2.pt")
    ap.add_argument("--transform-json",
                    default="checkpoints/flat_cnn_stars_v2_transform.json")
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--sigma-start", type=float, default=1.5e-6)
    ap.add_argument("--sigma-end", type=float, default=1.5e-6)
    ap.add_argument("--step-scale", type=float, default=1.2)
    ap.add_argument("--prox-steps", type=int, default=1)
    ap.add_argument("--modes", default="none,flux,std,max,minmax,pct,lsq")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, sched, transform, cfg = load_model(args.ckpt, args.transform_json, dev)
    op = PSFOperator(fits.getdata(args.psf_file).astype(np.float64), dev)
    s = fits.getdata(args.truth).astype(np.float64)
    y_np = fits.getdata(args.input).astype(np.float32) / args.flux_scale
    y = torch.from_numpy(y_np)[None, None].to(dev)
    t_xy, _ = detect(s, 5.0, 5, 4)
    tc, _ = concentration(s)
    print(f"truth: {len(t_xy)} sources, concentration {tc:.3f}, "
          f"flux {s.sum():.4e}\n")
    print(f"{'renorm':>8}{'compl':>8}{'spur':>8}{'conc':>7}{'flux':>7}"
          f"{'max/tru':>9}{'RMSE':>10}")
    for mode in args.modes.split(","):
        base = AsinhProx(model, sched, transform, n_steps=args.prox_steps)
        prox = RenormProx(base, mode)
        torch.manual_seed(0); np.random.seed(0)
        x, _ = pnp_pgd(y, op, prox, transform, n_iters=args.iters,
                       step_scale=args.step_scale,
                       sigma_start=args.sigma_start, sigma_end=args.sigma_end,
                       border_margin=4, verbose=False, nonneg=True)
        xn = x[0, 0].cpu().numpy()
        r_xy, _ = detect(xn, 5.0, 5, 4)
        pr = match(t_xy, r_xy, 2.5)
        c, _ = concentration(xn)
        sl = np.s_[4:60, 4:60]
        print(f"{mode:>8}{len(pr)/max(len(t_xy),1):8.1%}"
              f"{(len(r_xy)-len(pr))/max(len(r_xy),1):8.1%}{c:7.3f}"
              f"{xn[sl].sum()/s[sl].sum():7.3f}{xn.max()/s.max():9.3f}"
              f"{np.sqrt(np.mean((xn-s)[sl]**2)):10.2e}", flush=True)


if __name__ == "__main__":
    main()
