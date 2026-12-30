import komplot as kplt

import numpy as np
import scico.numpy as snp
import scico.random
from scico import functional, linop, loss, metric, random
from scico.optimize import AcceleratedPGM
from scico.optimize.pgm import AdaptiveBBStepSize, LineSearchStepSize
from scico.util import device_info
from scipy.ndimage import gaussian_filter

import sys
import numpy as np
from astropy.io import fits


def fits_to_npy(fits_path):
    """Load the first image HDU of a FITS file and save it as .npy."""
    with fits.open(fits_path) as hdul:
        # find the first HDU that actually contains image data
        data = None
        for hdu in hdul:
            if hdu.data is not None:
                data = np.asarray(hdu.data, dtype=np.float32)
                break
        if data is None:
            raise ValueError(f"No image data found in {fits_path}")

    print(f"{fits_path}: shape={data.shape}, dtype={data.dtype}, "
          f"min={data.min():.4g}, max={data.max():.4g}")
    return data



class NNL1Norm(functional.L1Norm):

    def __init__(self):
        self.l1n = functional.L1Norm()

    def __call__(self, x):
        return self.l1n.__call__(snp.clip(x, 0, None))

    def prox(self, v, lam: float = 1.0, **kwargs):
        return self.l1n.prox(v=snp.clip(v, 0, None), lam=lam)


"""
"""

npy = fits_to_npy('/home/alex/Downloads/m31bK100.fits')
x_gt = npy[1024:1024+256, 1024:1024+256].astype(np.float32)
#
#/home/alex/noir_ml/mycode/patches/sharp/fits/grid_00002_original.fits
"""
Set up the forward operator and create a test signal consisting of a
blurred signal with additive Gaussian noise.
"""
n = 7  # convolution kernel size

psf = np.zeros((n, n), dtype=np.float32)
psf[n//2, n//2] = 1.0
psf = gaussian_filter(psf, sigma=1.0)

A = linop.Convolve(h=psf, input_shape=x_gt.shape)

Ax = A(x_gt)  # blurred image
y, key = scico.random.poisson(Ax)
y = y.astype(np.float32)


f = loss.SquaredL2Loss(y=y, A=A)
g = 7e-1 * NNL1Norm()

x0 = y[n//2:-(n//2), n//2:-(n//2)]
maxiter = 500
L0 = linop.operator_norm(A, maxiter=10) ** 2
solver = AcceleratedPGM(
    f=f,
    g=g,
    L0=L0,
    x0=x0,
    step_size=LineSearchStepSize(),
    maxiter=maxiter,
    itstat_options={"display": True, "period": 50},
)

"""
Run the solver.
"""
print(f"Solving on {device_info()}\n")
x = np.clip(solver.solve(), 0, None)
hist = solver.itstat_object.history(transpose=True)


# PSNR in log domain
print(f"Reference: {metric.psnr(np.log(x_gt+1), np.log(x0+1)):.2f} dB  "
      f"Deconvolved: {metric.psnr(np.log(x_gt+1), np.log(x+1)):.2f} dB")


"""
Show the recovered image -- TRUE log-domain display.

The old code used np.log(x+1); with flux values ~1e-3 that offset dominates
(log(x+1) ~ x) so nothing is stretched. Use matplotlib LogNorm instead: a
genuine logarithmic color map with a floor a few decades below the peak, so
faint structure is visible. Figures are saved to PNG (works headless) as well
as shown interactively.
"""
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm


def logshow(ax, img, title, cmap="viridis", decades=3.0):
    img = np.asarray(img, dtype=np.float64)
    vmax = float(img.max())
    if vmax <= 0:                       # degenerate: fall back to linear
        ax.imshow(img, origin="lower", cmap=cmap)
    else:
        pos = img[img > 0]
        vmin = float(np.percentile(pos, 30)) if pos.size else vmax * 1e-3
        # clamp the displayed dynamic range to `decades` below the peak
        vmin = min(max(vmin, vmax * 10 ** (-decades)), vmax * 0.5)
        ax.imshow(np.clip(img, vmin, vmax), origin="lower", cmap=cmap,
                  norm=LogNorm(vmin=vmin, vmax=vmax))
    ax.set_title(title, fontsize=10)
    ax.axis("off")


nc = n // 2
yc = y[nc:-nc, nc:-nc]
fig, ax = plt.subplots(nrows=1, ncols=3, figsize=(15, 5))
logshow(ax[0], x_gt, "Ground truth (log)")
logshow(ax[1], yc, "Blurred, noisy: %.2f dB (log)" % metric.psnr(x_gt, yc))
logshow(ax[2], x, "Deconvolved: %.2f dB (log)" % metric.psnr(x_gt, solver.x))
fig.tight_layout()
fig.savefig("deconv_sparse_03_images.png", dpi=140)
print("saved deconv_sparse_03_images.png")


"""
Plot convergence statistics (log-scale y-axis).
"""
fig2, ax2 = plt.subplots(nrows=1, ncols=2, figsize=(12, 5))
for a, series, ttl in ((ax2[0], np.asarray(hist.Objective), "Objective function"),
                       (ax2[1], np.asarray(hist.Residual), "Residuals")):
    if np.all(series > 0):
        a.semilogy(series)
    else:                               # guard: semilogy needs positive values
        a.plot(series)
    a.set_title(ttl)
    a.set_xlabel("Iteration")
ax2[0].set_ylabel("Functional value")
fig2.tight_layout()
fig2.savefig("deconv_sparse_03_convergence.png", dpi=140)
print("saved deconv_sparse_03_convergence.png")

try:
    plt.show()
except Exception:
    pass
