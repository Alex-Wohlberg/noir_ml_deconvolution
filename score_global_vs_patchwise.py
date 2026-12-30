"""Score the GLOBAL 512x512 deconvolution through compare_ef_all's metric path.

admm_diffusion_deconvolve's own [compare] block and compare_ef_all use
DIFFERENT definitions -- l160 scores 0.1615 in the first and 0.1297 in the
second, on identical data -- because the in-script one fits a gain only while
compare_ef_all fits gain AND offset, and the crops differ. So the global run's
printed 0.5332 CANNOT be read against the patchwise arms' 0.1762. This script
recomputes everything through the single compare_ef_all definition:

    fwd_resid(m) = || g*A m + s - ef || / || ef ||   over the same interior
                   crop, with (g, s) least-squares per image

so global-vs-patchwise-vs-l160 is one table with one metric.

The comparison is still not perfectly controlled -- the global run normalizes
with --match-flux (scale 1.542) while the patchwise arms use the pre-built
dataset (scale 1.450). Both target the same domain by different routes. Read
the STRUCTURAL columns (seams, floor) as the point; treat a small fwd_resid
difference as within that slop.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/alex/noir_ml/mycode")
from red_pnp_deconvolve import TorchNorm, load_kernel, make_otf
import solver_metrics as sm
from compare_ef_all import load_arm, mosaic, affine_to, PSF, EDGE

DATA = "m32_ef_v2_f555w"
GLOBAL = Path("ef_out/global_normless/val_recon.npy")

obs0, ref0, _, meta0 = load_arm("ef_out/v2_f555w_normless", DATA)
ef_m, ref_m = mosaic(obs0, meta0), mosaic(ref0, meta0)
R, C = ef_m.shape
Km = make_otf(load_kernel(PSF), (R, C), torch.device("cpu"))
inner = np.s_[EDGE:R - EDGE, EDGE:C - EDGE]


def fwd_resid(m):
    t = torch.from_numpy(np.ascontiguousarray(m))[None, None].double()
    Ax = torch.fft.irfft2(Km * torch.fft.rfft2(t), s=(R, C)).numpy()[0, 0]
    a, e = Ax[inner].ravel(), ef_m[inner].ravel()
    g, s = np.linalg.lstsq(np.stack([a, np.ones_like(a)], 1), e, rcond=None)[0]
    return float(np.linalg.norm(g * a + s - e) / np.linalg.norm(e))


def seam_score(m, step=64):
    """Discontinuity across the tile boundaries, relative to the interior.

    A patchwise mosaic solves each 64px tile independently, so any seam shows
    up as a step at x,y = 64k that the interior does not have. 1.0 = no seam.
    """
    d = np.abs(np.diff(m, axis=1))
    bnd = np.mean([d[:, k - 1].mean() for k in range(step, m.shape[1], step)])
    cols = [c for c in range(1, m.shape[1] - 1) if c % step not in (0, step - 1)]
    return float(bnd / np.mean(d[:, cols]))


g_raw = np.load(GLOBAL)
g_img = g_raw[0, 0] if g_raw.ndim == 4 else g_raw.squeeze()
print(f"[global] {GLOBAL} shape {g_raw.shape} -> {g_img.shape}")
if g_img.shape != ef_m.shape:
    raise SystemExit(f"global {g_img.shape} != mosaic {ef_m.shape}")

patch_m = mosaic(np.load("ef_out/v2_f555w_normless/val_recon.npy")[:, 0], meta0)
rows = [
    ("ef (input)", ef_m, np.nan),
    ("l160 (rival)", ref_m, 1.0),
    ("normless PATCHWISE", *affine_to(patch_m, ref_m)[::-1][::-1]),
    ("normless GLOBAL", *affine_to(g_img, ref_m)[::-1][::-1]),
]

hdr = (f"{'image':<24}{'fwd_resid':>11}{'gain':>8}{'conc':>8}"
       f"{'zero%':>8}{'seam':>8}")
print(f"\n  ONE metric definition (compare_ef_all's). l160 is a rival, not a "
      f"truth.\n  seam: mean |gradient| across 64px tile boundaries / "
      f"interior. 1.0 = seamless.\n")
print(hdr); print("-" * len(hdr))
peaks = sm.find_peaks(ref0)
ipk = sm.interior_peaks(peaks, 64, 64)
for name, m, g in rows:
    raw = {"ef (input)": obs0, "l160 (rival)": ref0}.get(name)
    if raw is not None:
        conc = sm.concentration(raw, ipk)
        zero = 100 * float((raw <= 0).mean())
    elif "PATCHWISE" in name:
        r = np.load("ef_out/v2_f555w_normless/val_recon.npy")[:, 0]
        conc = sm.evaluate(r, ref0, peaks)["concentration"]
        zero = 100 * float((r == 0).mean())
    else:
        # Re-tile the global image on the SAME 64-patch grid, so concentration
        # and the photometry go through the identical per-patch code path the
        # patchwise arm uses. This measures the same image; it just presents it
        # in the layout sm.evaluate expects.
        y0, x0 = meta0["region"][0], meta0["region"][2]
        P = meta0["patch"]
        tiles = np.stack([g_img[yy - y0:yy - y0 + P, xx - x0:xx - x0 + P]
                          for yy, xx in meta0["corners"]])
        conc = sm.evaluate(tiles, ref0, peaks)["concentration"]
        zero = 100 * float((g_img == 0).mean())
    gs = f"{g:>8.3f}" if np.isfinite(g) else f"{'':>8}"
    cs = f"{conc:>8.3f}" if np.isfinite(conc) else f"{'--':>8}"
    print(f"{name:<24}{fwd_resid(m):>11.4f}{gs}{cs}{zero:>8.1f}"
          f"{seam_score(m):>8.3f}")

print("\n  NOTE: the global run's own printout said fwd 0.5332 against l160's "
      "0.1615.\n  Those are a DIFFERENT definition (gain-only fit, different "
      "crop) and must not\n  be read against the patchwise table. The column "
      "above is the comparable one.")
