"""
sparse_deconvolve.py

Classical regularized deconvolution -- NO diffusion model, no learned prior.
Standalone: numpy + scipy only. This is the "basics" baseline to see how far
a plain hand-crafted regularizer gets on its own.

Solves
        min_x   0.5 || C x - y ||_2^2  +  lambda * R(x)      (optionally x >= 0)

  * C is PSF convolution (Gaussian sigma, or a kernel FITS/npy).
  * R(x) is the regularizer:
        l1   -> sum |x|         (SPARSITY: the prox is soft-thresholding,
                                 the classic CLEAN/LASSO deconvolution that
                                 concentrates flux into few bright pixels --
                                 exactly the point-source behaviour the data
                                 term alone cannot provide)
        l2   -> 0.5 ||x||^2      (Tikhonov / ridge: smooth shrinkage)
        tv   -> anisotropic total variation (edge-preserving smoothing)

Algorithm: proximal gradient descent (ISTA) with optional FISTA acceleration
(Nesterov momentum + adaptive restart). Deterministic prox -> FISTA converges
fast and cleanly here (unlike the stochastic diffusion prox).

Input:  a 2-D image as .fits or .npy  (this is the blurry observation y).
Output: <out-dir>/<name>_deconv.{npy,fits}, a comparison PNG, and the
        objective-history plot.

Usage:
  python sparse_deconvolve.py \
      --input convcheck/grid_00002_original_conv.fits \
      --psf-sigma 2.0 --reg l1 --reg-weight 1e-6 --iters 500 \
      --truth patches/sharp/fits/grid_00002_original.fits \
      --out-dir sparse_deconv_out
"""

import argparse
import os

import numpy as np
from scipy.signal import fftconvolve

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm


# ----------------------------------------------------------------------------
# I/O
# ----------------------------------------------------------------------------
def load_image(path):
    """Load a 2-D image from .npy or .fits, squeezed to 2 dims."""
    if path.endswith(".npy"):
        a = np.load(path)
    else:
        from astropy.io import fits
        a = fits.getdata(path)
    a = np.nan_to_num(np.asarray(a, dtype=np.float64).squeeze(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    if a.ndim != 2:
        raise ValueError(f"expected a 2-D image, got shape {a.shape}")
    return a


def save_fits(path, arr):
    from astropy.io import fits
    fits.PrimaryHDU(arr.astype(np.float32)).writeto(path, overwrite=True)


# ----------------------------------------------------------------------------
# Forward operator: PSF convolution and its adjoint
# ----------------------------------------------------------------------------
def gaussian_kernel(sigma, truncate=4.0):
    r = max(1, int(truncate * sigma + 0.5))
    ax = np.arange(-r, r + 1)
    xx, yy = np.meshgrid(ax, ax)
    k = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    return k / k.sum()


class Conv:
    """C x = k * x (unit-sum kernel, 'same');  C^T x = flip(k) * x."""

    def __init__(self, kernel):
        s = kernel.sum()
        if not np.isclose(s, 1.0, rtol=1e-6):
            print(f"[psf] kernel sum {s:.4g}; renormalizing to 1 "
                  f"(flux conservation)")
            kernel = kernel / s
        self.k = kernel
        self.kT = kernel[::-1, ::-1]

    def C(self, x):
        return fftconvolve(x, self.k, mode="same")

    def CT(self, x):
        return fftconvolve(x, self.kT, mode="same")

    def lipschitz(self, shape, n_iter=60):
        """Largest eigenvalue of C^T C via power iteration -> step bound.
        For a unit-sum kernel this is ~1 (gain 1 at DC)."""
        rng = np.random.default_rng(0)
        v = rng.standard_normal(shape)
        v /= np.linalg.norm(v)
        for _ in range(n_iter):
            v = self.CT(self.C(v))
            n = np.linalg.norm(v)
            if n == 0:
                break
            v /= n
        return float((self.CT(self.C(v)) * v).sum() / (v * v).sum())


# ----------------------------------------------------------------------------
# Regularizer proximal operators
# ----------------------------------------------------------------------------
def prox_reg(v, thr, reg, nonneg):
    """Proximal operator of thr * R(.) evaluated at v (+ optional x >= 0)."""
    if reg == "l1":
        # soft-thresholding; with x >= 0 the negative branch is just clipped
        if nonneg:
            return np.maximum(v - thr, 0.0)
        return np.sign(v) * np.maximum(np.abs(v) - thr, 0.0)
    if reg == "l2":
        out = v / (1.0 + thr)                  # ridge shrinkage
        return np.maximum(out, 0.0) if nonneg else out
    if reg == "tv":
        out = _prox_tv(v, thr, n_iter=20)
        return np.maximum(out, 0.0) if nonneg else out
    raise ValueError(f"unknown reg '{reg}'")


def _grad2d(x):
    gx = np.zeros_like(x); gy = np.zeros_like(x)
    gx[:, :-1] = x[:, 1:] - x[:, :-1]
    gy[:-1, :] = x[1:, :] - x[:-1, :]
    return gx, gy


def _div2d(px, py):
    div = np.zeros_like(px)
    div[:, 1:] += px[:, :-1]; div[:, :-1] -= px[:, :-1]
    div[1:, :] += py[:-1, :]; div[:-1, :] -= py[:-1, :]
    return div


def _prox_tv(b, weight, n_iter=20):
    """Anisotropic-ish TV prox via Chambolle's dual projection."""
    px = np.zeros_like(b); py = np.zeros_like(b)
    tau = 0.25
    for _ in range(n_iter):
        gx, gy = _grad2d(_div2d(px, py) - b / max(weight, 1e-30))
        denom = 1.0 + tau * np.hypot(gx, gy)
        px = (px + tau * gx) / denom
        py = (py + tau * gy) / denom
    return b - weight * _div2d(px, py)


def reg_value(x, reg):
    if reg == "l1":
        return float(np.abs(x).sum())
    if reg == "l2":
        return float(0.5 * (x ** 2).sum())
    if reg == "tv":
        gx, gy = _grad2d(x)
        return float(np.hypot(gx, gy).sum())
    return 0.0


# ----------------------------------------------------------------------------
# Proximal-gradient / FISTA solver
# ----------------------------------------------------------------------------
def solve(y, op, lam, iters, reg="l1", nonneg=True, accel=True,
          step_scale=1.0, mask=None, init="zero", verbose=True):
    if mask is None:
        mask = np.ones_like(y)
    L = op.lipschitz(y.shape)
    gamma = step_scale / L
    thr = lam * gamma

    x = np.zeros_like(y) if init == "zero" else y.copy()
    z = x.copy()
    t = 1.0
    prev_obj = np.inf
    hist = []
    log_every = max(1, iters // 10)
    for k in range(iters):
        pt = z if accel else x
        grad = op.CT(mask * (op.C(pt) - y))
        x_new = prox_reg(pt - gamma * grad, thr, reg, nonneg)

        data = 0.5 * float(np.sum((mask * (op.C(x_new) - y)) ** 2))
        obj = data + lam * reg_value(x_new, reg)

        if accel:
            if obj > prev_obj:                 # adaptive restart
                t = 1.0
                z = x_new
            else:
                t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
                z = x_new + ((t - 1.0) / t_new) * (x_new - x)
                t = t_new
            prev_obj = obj
        x = x_new
        hist.append({"obj": obj, "data": data})
        if verbose and (k % log_every == 0 or k == iters - 1):
            print(f"  iter {k+1:4d}/{iters}  obj={obj:.4e}  "
                  f"data={data:.4e}  nnz={np.mean(x>0):.3f}")
    return x, hist


# ----------------------------------------------------------------------------
# Display
# ----------------------------------------------------------------------------
def _sig_std(a, iters=5, k=3.0):
    a = np.asarray(a, np.float64).ravel().copy()
    for _ in range(iters):
        m, s = np.median(a), np.std(a)
        keep = np.abs(a - m) < k * s
        if keep.sum() in (0, a.size):
            break
        a = a[keep]
    return float(np.std(a))


def show(ax, img, title):
    lw = max(_sig_std(img), 1e-30)
    ax.imshow(img, origin="lower", cmap="gray",
              norm=AsinhNorm(linear_width=lw, vmin=float(img.min()),
                             vmax=float(img.max())))
    ax.set_title(title, fontsize=10)
    ax.axis("off")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(
        description="Classical L2 + sparsity deconvolution (no diffusion model)")
    p.add_argument("--input", required=True,
                   help="blurry observation, .fits or .npy (2-D)")
    p.add_argument("--truth", default=None,
                   help="optional sharp reference for comparison panels/metrics")
    p.add_argument("--psf-sigma", type=float, default=2.0,
                   help="Gaussian PSF sigma in px (used if no --psf-file)")
    p.add_argument("--psf-file", default=None,
                   help="PSF kernel as .fits/.npy instead of a Gaussian")
    p.add_argument("--reg", choices=["l1", "l2", "tv"], default="l1",
                   help="regularizer: l1=sparsity (default), l2=Tikhonov, tv")
    p.add_argument("--reg-weight", type=float, default=1e-6,
                   help="lambda; raise -> sparser/smoother, lower -> data-driven")
    p.add_argument("--iters", type=int, default=500)
    p.add_argument("--step-scale", type=float, default=1.0)
    p.add_argument("--no-nonneg", dest="nonneg", action="store_false",
                   help="disable the x >= 0 constraint")
    p.add_argument("--no-accel", dest="accel", action="store_false",
                   help="use plain ISTA instead of FISTA")
    p.add_argument("--init", choices=["zero", "obs"], default="zero")
    p.add_argument("--border-margin", type=int, default=0,
                   help="mask this many border px out of the data term")
    p.add_argument("--out-dir", default="sparse_deconv_out")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    y = load_image(args.input)
    H, W = y.shape
    if args.psf_file:
        op = Conv(load_image(args.psf_file))
        psf_desc = f"kernel {args.psf_file}"
    else:
        op = Conv(gaussian_kernel(args.psf_sigma))
        psf_desc = f"Gaussian sigma={args.psf_sigma}"
    print(f"Input {args.input}  shape {y.shape}  sum {y.sum():.4e}")
    print(f"PSF: {psf_desc};  reg={args.reg} lambda={args.reg_weight:g}  "
          f"nonneg={args.nonneg}  accel={'FISTA' if args.accel else 'ISTA'}")

    mask = np.ones((H, W))
    m = args.border_margin
    if m > 0:
        mask[:m, :] = 0; mask[-m:, :] = 0; mask[:, :m] = 0; mask[:, -m:] = 0

    x, hist = solve(y, op, args.reg_weight, args.iters, reg=args.reg,
                    nonneg=args.nonneg, accel=args.accel,
                    step_scale=args.step_scale, mask=mask, init=args.init)

    base = os.path.splitext(os.path.basename(args.input))[0]
    np.save(os.path.join(args.out_dir, f"{base}_deconv.npy"), x.astype(np.float32))
    save_fits(os.path.join(args.out_dir, f"{base}_deconv.fits"), x)

    # ---- metrics ----
    inner = np.s_[m:H - m, m:W - m] if m > 0 else np.s_[:, :]
    res = np.linalg.norm((op.C(x) - y)[inner]) / max(np.linalg.norm(y[inner]), 1e-30)
    print(f"\n[result] ||Cx - y|| / ||y|| (interior) = {res:.4f}")
    print(f"[result] nonzero-pixel fraction        = {np.mean(x > 0):.4f}")
    truth = None
    if args.truth:
        truth = load_image(args.truth)
        r = x[inner].sum() / max(truth[inner].sum(), 1e-30)
        rmse = float(np.sqrt(np.mean((x - truth)[inner] ** 2)))
        print(f"[result] flux(x)/flux(truth)           = {r:.4f}")
        print(f"[result] RMSE(x, truth)                = {rmse:.4e}")

    # ---- figure ----
    npan = 3 if truth is not None else 2
    fig, ax = plt.subplots(1, npan + 1, figsize=(4 * (npan + 1), 4))
    show(ax[0], y, "blurry input y")
    show(ax[1], x, f"deconv ({args.reg}, lam={args.reg_weight:g}, {args.iters} it)")
    if truth is not None:
        show(ax[2], truth, "true sharp")
    objs = [h["obj"] for h in hist]
    ax[-1].semilogy(objs)
    ax[-1].set_title("objective  0.5||Cx-y||^2 + lam R(x)", fontsize=9)
    ax[-1].set_xlabel("iteration")
    fig.tight_layout()
    png = os.path.join(args.out_dir, f"{base}_deconv.png")
    fig.savefig(png, dpi=140)
    plt.close(fig)
    print(f"\nWrote {os.path.join(args.out_dir, base + '_deconv.fits')}")
    print(f"Wrote {os.path.join(args.out_dir, base + '_deconv.npy')}")
    print(f"Wrote {png}")


if __name__ == "__main__":
    main()
