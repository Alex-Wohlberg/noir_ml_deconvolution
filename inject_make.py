"""Build a synthetic data directory with ARTIFICIAL STARS injected, so that
completeness can be measured against a catalogue of KNOWN input fluxes.

Why this is needed
------------------
completeness_analysis.py builds its input catalogue by peak-finding in the
truth image. That imposes a selection: a star only enters the sample if it was
already a clean local maximum, so nothing below the truth detection threshold
is ever counted and the measured completeness is biased high. In these
confusion-limited fields the catalogue saturates at ~2000 sources no matter
how far the threshold is lowered (5.0 -> 1.5 sigma buys 1766 -> 2001), because
faint stars are not local maxima at all -- they are buried in the wings of
brighter neighbours. Injecting sources of known flux removes that selection
entirely.

How
---
The real pair is (ideal, observed) with observed = conv(ideal, psf) + noise --
verified: residual std 3.0e-02, 5.9% of the observed std, correlation 0.998.
So an artificial star is added as

    ideal_inj    = ideal    + delta(x, y) * F
    observed_inj = observed + conv(delta(x, y) * F, psf)

i.e. a noiseless scaled PSF added to the real observation, which is the
standard artificial-star-test construction: the star inherits the real image's
noise and crowding rather than a simulated version of them.

Both arrays are then re-normalized with the dataset's own asinh transform and
written as a drop-in data directory, so EVERY solver runs unmodified:

    python inject_make.py --seed 0 --out-dir inject/seed0
    python admm_diffusion_deconvolve.py --data-dir inject/seed0 ...
    python l1_deconvolve.py             --data-dir inject/seed0 ...
    python cond_sample_npy.py           --data-dir inject/seed0 ...

Injected positions are kept --clear-pad px away from any pre-existing truth
peak so that a detection near an injected position is unambiguously the
injected star and not its neighbour. That mildly favours less-crowded
positions, so the resulting completeness is a slight OVER-estimate; the
alternative (allowing exact overlap) makes recovery unattributable.
"""
import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from photutils.detection import find_peaks as _find_peaks

from red_pnp_deconvolve import TorchNorm, make_otf, parse_indices


def existing_peaks(img, nsigma=2.0, box=5):
    _, med, std = sigma_clipped_stats(img, sigma=3.0)
    t = _find_peaks(img, threshold=med + nsigma * std, box_size=box)
    if t is None or len(t) == 0:
        return np.empty((0, 2))
    return np.column_stack([np.asarray(t["x_peak"], float),
                            np.asarray(t["y_peak"], float)])


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path,
                   default=Path("/home/alex/noir_ml/global/ml-decon/data/m31bK50"))
    p.add_argument("--split", default="val")
    p.add_argument("--indices", default="0:16")
    p.add_argument("--psf-file", default="psf_50_true.fits")
    p.add_argument("--n-inject", type=int, default=25,
                   help="artificial stars per patch. These fields already hold "
                        "~125 real sources per 64x64 patch, so this is a ~20% "
                        "density increase; much more and the injection itself "
                        "changes the confusion level being measured.")
    p.add_argument("--fmin", type=float, default=0.02,
                   help="injected fluxes are log-uniform on [fmin, fmax], in "
                        "PHYSICAL flux. The measured 50%% limits sit near "
                        "0.12-0.18, so this brackets the crossing.")
    p.add_argument("--fmax", type=float, default=10.0)
    p.add_argument("--clear-pad", type=float, default=2.5,
                   help="minimum separation from any pre-existing truth peak")
    p.add_argument("--edge", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    norms = json.loads((args.data_dir / "norm.json").read_text())
    obs_norm, ideal_norm = TorchNorm(norms["observed"]), TorchNorm(norms["ideal"])

    observed = np.load(args.data_dir / f"{args.split}_observed.npy")
    ideal = np.load(args.data_dir / f"{args.split}_ideal.npy")
    idx = parse_indices(args.indices, len(observed))
    O = obs_norm.inverse(torch.from_numpy(observed[idx]).float())
    I = ideal_norm.inverse(torch.from_numpy(ideal[idx]).float())
    B, _, H, W = I.shape

    K = make_otf(fits.getdata(args.psf_file).astype(float), (H, W), "cpu")

    rows = []
    deltas = torch.zeros_like(I)
    for i in range(B):
        img = I[i, 0].numpy()
        taken = existing_peaks(img)
        placed = 0
        guard = 0
        while placed < args.n_inject and guard < 20000:
            guard += 1
            x = rng.uniform(args.edge, W - args.edge)
            y = rng.uniform(args.edge, H - args.edge)
            if len(taken) and np.hypot(taken[:, 0] - x,
                                       taken[:, 1] - y).min() < args.clear_pad:
                continue
            f = float(10 ** rng.uniform(np.log10(args.fmin),
                                        np.log10(args.fmax)))
            # Delta on the nearest pixel: the truth image's real stars are
            # single-pixel deltas too, so aperture photometry treats injected
            # and real sources identically.
            xi, yi = int(round(x)), int(round(y))
            deltas[i, 0, yi, xi] += f
            taken = np.vstack([taken, [[xi, yi]]]) if len(taken) else \
                np.array([[float(xi), float(yi)]])
            rows.append(dict(patch=i, x=xi, y=yi, flux=f))
            placed += 1
        if placed < args.n_inject:
            print(f"  patch {i}: only placed {placed}/{args.n_inject}")

    I_inj = I + deltas
    O_inj = O + torch.fft.irfft2(torch.fft.rfft2(deltas) * K, s=(H, W))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.out_dir / f"{args.split}_ideal.npy",
            ideal_norm.forward(I_inj).numpy().astype(np.float32))
    np.save(args.out_dir / f"{args.split}_observed.npy",
            obs_norm.forward(O_inj).numpy().astype(np.float32))
    shutil.copy(args.data_dir / "norm.json", args.out_dir / "norm.json")
    with open(args.out_dir / "catalog.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["patch", "x", "y", "flux"])
        w.writeheader(); w.writerows(rows)

    # Round-trip check: the asinh forward is unclipped but sinh is explosive,
    # so a bright injection could in principle leave the represented range.
    back = ideal_norm.inverse(ideal_norm.forward(I_inj))
    err = float((back - I_inj).abs().max())
    print(f"[inject] {B} patches x {args.n_inject} stars = {len(rows)} injected")
    print(f"[inject] flux {args.fmin:g}-{args.fmax:g}, "
          f"normalized ideal range [{ideal_norm.forward(I_inj).min():.3f}, "
          f"{ideal_norm.forward(I_inj).max():.3f}]")
    print(f"[inject] norm round-trip max abs error {err:.3e}")
    print(f"[inject] wrote {args.out_dir}")


if __name__ == "__main__":
    main()
