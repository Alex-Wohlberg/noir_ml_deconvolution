"""Unpack final_out/final_recons.npz into per-method FITS directories so the
existing photometry tools (completeness_analysis.py, photometry_compare.py)
can be pointed at it.

Those tools glob FITS and pair a reconstruction with its truth by FILENAME, so
every method writes the same basenames (patch_00.fits ...) into its own dir:

    final_out/fits/truth/patch_00.fits
    final_out/fits/ADMM/patch_00.fits
    ...

Also accepts a single .npy -- e.g. the val_recon.npy that
admm_diffusion_deconvolve.py / red_pnp_deconvolve.py write -- so a solver run
can be converted after the fact without re-running it:

    python final_out_fits.py --npz admm_tuned/val_recon.npy \\
           --out-dir admm_tuned/fits --name recon

Usage:  python final_out_fits.py [--npz final_out/final_recons.npz]
"""
import argparse
from pathlib import Path

import numpy as np
from astropy.io import fits


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--npz", type=Path, default=Path("final_out/final_recons.npz"),
                   help=".npz of named (B,H,W) arrays, or a single .npy "
                        "of shape (B,H,W) or (B,1,H,W)")
    p.add_argument("--out-dir", type=Path, default=Path("final_out/fits"))
    p.add_argument("--name", default="recon",
                   help="subdirectory name when --npz is a single .npy")
    args = p.parse_args()

    if args.npz.suffix == ".npy":
        d = {args.name: np.load(args.npz)}
    else:
        z = np.load(args.npz)
        d = {k: z[k] for k in z.files}

    for key in d:
        a = d[key]
        if a.ndim == 4 and a.shape[1] == 1:      # (B,1,H,W) -> (B,H,W)
            a = a[:, 0]
        sub = args.out_dir / key
        sub.mkdir(parents=True, exist_ok=True)
        for i in range(a.shape[0]):
            fits.writeto(sub / f"patch_{i:02d}.fits",
                         a[i].astype(np.float32), overwrite=True)
        print(f"{key:<12} {a.shape[0]} patches -> {sub}")


if __name__ == "__main__":
    main()
