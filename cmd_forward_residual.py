"""
cmd_forward_residual.py

The one OBJECTIVE column for the ef/l160 and ef/l640 pairs: how well does each
candidate x explain the observed frame through the known operator? Everything
else in this comparison is agreement-with-a-rival, which is symmetric and says
as much about the rival as about us.

TWO TRAPS, both of which have produced wrong numbers here before.

1. **Compute it on the MOSAIC, not per patch.** A 31 px PSF on a 64 px patch
   with periodic FFT boundaries wraps so hard that the reference deconvolution
   scores 0.61 patchwise against its real 0.168. The solver's own printed
   `||Az-b||/||b||` is the patchwise number and is NOT comparable to a
   published residual. The 64 patches tile the region exactly (stride =
   patch = 64), so they mosaic back to a 512^2 image and the residual can be
   evaluated on the interior, away from the mosaic edge.

2. **Fit gain AND offset.** In the normalized domain the pair carries an
   offset larger than the observed background median; a gain-only fit leaves
   it in the residual and reports 0.61 for the reference. But then read the
   RAW column when judging a SKY choice -- a gain+offset fit absorbs a
   constant sky error by construction, so it cannot credit or blame one.

And the standing rule: `floor_frac` and `||Az-b||` are to be MATCHED, not
minimised. The reference is not a truth, but it is a candidate x that a
different method arrived at, so its residual is the natural scale to read ours
against.

Usage:
    python cmd_forward_residual.py --run-dir cmd_bands
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import sys
sys.path.insert(0, "/home/alex/noir_ml/mycode")
from red_pnp_deconvolve import TorchNorm, load_kernel, make_otf  # noqa: E402

ML = Path("/home/alex/noir_ml/global/ml-decon")
BANDS = ("f435w", "f555w")
PSF = {"f435w": "psf_m32_v2_centred.fits", "f555w": "psf_m32v_v2_centred.fits"}


def mosaic(cube, corners, y0, x0, H, W):
    out = np.zeros((H, W))
    for k, (yy, xx) in enumerate(corners):
        p = cube[k]
        out[yy - y0:yy - y0 + p.shape[0], xx - x0:xx - x0 + p.shape[1]] = p
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, default=Path("cmd_bands"))
    ap.add_argument("--data-prefix", default="m32_band",
                   help="dataset family under ml-decon/data: m32_band for the "
                        "64-px per-band run, m32_wide for the 128-px shared "
                        "wide run. The MOSAIC residual is the whole point of "
                        "this script -- it is what makes those two comparable, "
                        "since a 31-px PSF wraps far harder on a 64-px patch "
                        "than a 128-px one and the solver's own per-patch "
                        "number is inflated by exactly that.")
    ap.add_argument("--trim", type=int, default=32,
                   help="interior margin dropped before scoring, so the "
                        "mosaic's own outer boundary does not count")
    args = ap.parse_args()

    print(f"{'band':7s} {'x':26s} {'raw':>8s} {'gain+offset fit':>16s}")
    for band in BANDS:
        d = ML / f"data/{args.data_prefix}_{band}"
        meta = json.loads((d / "meta.json").read_text())
        n = json.loads((d / "norm.json").read_text())
        corners = [tuple(c) for c in meta["corners"]]
        y0, y1, x0, x1 = meta["region"]
        H, W = y1 - y0, x1 - x0
        sky = meta["normalization"]["sky_sparse"]

        obs = TorchNorm(n["observed"]).inverse(torch.from_numpy(
            np.load(d / "val_observed.npy")).double()).numpy()[:, 0]
        riv = np.load(d / "val_ideal.npy")[:, 0].astype(np.float64)
        rec = np.load(args.run_dir / band / "val_recon.npy")[:, 0]

        b = mosaic(obs, corners, y0, x0, H, W)
        K = make_otf(load_kernel(PSF[band]), (H, W), torch.device("cpu"))
        t = args.trim
        sl = (slice(t, H - t), slice(t, W - t))

        def resid(x, add_sky):
            Ax = torch.fft.irfft2(K * torch.fft.rfft2(
                torch.from_numpy(x)[None, None]), s=(H, W)).numpy()[0, 0]
            if add_sky:
                Ax = Ax + sky
            r = np.linalg.norm((Ax - b)[sl]) / np.linalg.norm(b[sl])
            # gain + offset fit, which absorbs a constant sky error
            A = np.stack([Ax[sl].ravel(), np.ones(Ax[sl].size)], 1)
            g, c = np.linalg.lstsq(A, b[sl].ravel(), rcond=None)[0]
            rf = np.linalg.norm((g * Ax + c)[sl] - b[sl]) / np.linalg.norm(b[sl])
            return r, rf

        got = {}
        for label, x, add in (("ours (sparse, +sky)",
                               mosaic(rec, corners, y0, x0, H, W), True),
                              ("reference (image, no sky)",
                               mosaic(riv, corners, y0, x0, H, W), False)):
            r, rf = resid(x, add)
            got[label.split()[0]] = rf
            print(f"{band:7s} {label:26s} {r:8.4f} {rf:16.4f}")
        print(f"{band:7s} {'ours / reference':26s} {'':8s} "
              f"{got['ours'] / got['reference']:16.3f}  <- COMPARE ARMS ON THIS")
    print("\nMATCH the reference's row, do not beat it: a residual far BELOW "
          "it means fitting model error and noise.")
    print("\nAcross ARMS, read only the RATIO. The relative residual's "
          "denominator ||b|| is\ndominated by the normalization's pedestal c, "
          "which differs between datasets\n(207 vs 386), so the absolute "
          "numbers are not comparable arm-to-arm even for\nthe identical "
          "reference image -- it shifts 0.1158 -> 0.1296 on scaling alone.")


if __name__ == "__main__":
    main()
