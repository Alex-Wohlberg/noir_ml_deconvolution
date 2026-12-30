"""
view_noised.py

Show what the diffusion model actually sees during training: the sharp
patches after the forward noising process q_sample, at a range of
timesteps.

Uses the SAME pipeline as training -- StarPatchDataset (asinh + net-space
affine) and Schedule.q_sample -- so what you see is literally the network's
input, not an approximation.

    x_t = sqrt(abar_t) * x0  +  sqrt(1 - abar_t) * eps

Rows = patches, columns = timesteps. Two display modes:

  --space net    (default) what the network receives. A FIXED grey scale is
                 used across the whole grid so the signal genuinely
                 disappearing into the noise is visible. This is the honest
                 view -- per-panel autoscaling hides exactly the thing you
                 want to see.
  --space flux   mapped back through net_to_flux, with a per-panel asinh
                 stretch. Easier on the eye, but the autoscale makes high-t
                 panels look more informative than they are.

Usage:
  python view_noised.py --n-patches 4 --timesteps 0,5,20,50,100,200,299
  python view_noised.py --ckpt checkpoints/flat_cnn_stars_v3_best.pt \
      --transform-json checkpoints/flat_cnn_stars_v3_transform.json
"""

import argparse
import os

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm

from astro_transforms import AsinhTransform
from flat_cnn_diffusion import Schedule, StarPatchDataset


def _sig_std(a, iters=5, k=3.0):
    a = np.asarray(a, np.float64).ravel().copy()
    for _ in range(iters):
        m, s = np.median(a), np.std(a)
        keep = np.abs(a - m) < k * s
        if keep.sum() in (0, a.size):
            break
        a = a[keep]
    return float(np.std(a))


def main():
    p = argparse.ArgumentParser(
        description="Visualize the forward noising (q_sample) applied to "
                    "the sharp training patches")
    p.add_argument("--data-dir", default="patches/sharp/fits")
    p.add_argument("--transform-json",
                   default="checkpoints/flat_cnn_stars_v3_transform.json")
    p.add_argument("--timesteps-total", type=int, default=300,
                   help="T used by the Schedule (must match training)")
    p.add_argument("--timesteps", default="0,5,20,50,100,200,299",
                   help="comma-separated t values to display")
    p.add_argument("--n-patches", type=int, default=4)
    p.add_argument("--space", choices=["net", "flux"], default="net")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-patches", type=int, default=400,
                   help="how many patches to load before sampling from them")
    p.add_argument("--out", default="noised_preview.png")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    transform = (AsinhTransform.load(args.transform_json)
                 if os.path.exists(args.transform_json) else None)
    if transform is None:
        raise SystemExit(f"transform JSON not found: {args.transform_json}")

    ds = StarPatchDataset(args.data_dir, transform=transform,
                          max_patches=args.max_patches)
    sched = Schedule(timesteps=args.timesteps_total, device=torch.device("cpu"))
    ts = [int(v) for v in args.timesteps.split(",")]

    idx = np.random.choice(len(ds), size=min(args.n_patches, len(ds)),
                           replace=False)
    x0 = torch.stack([ds[int(i)][0] for i in idx])        # (N,1,H,W) net space
    print(f"loaded {len(ds)} patches; showing {len(idx)}")
    print(f"net-space x0: range [{x0.min():.2f}, {x0.max():.2f}], "
          f"std {x0.std():.3f}")

    # fixed grey scale for the net view: the data range, so the signal
    # visibly drowns as t grows instead of being autoscaled back up
    lo, hi = float(x0.min()), float(x0.max())

    n_rows, n_cols = len(idx), len(ts)
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(2.1 * n_cols, 2.2 * n_rows))
    axes = np.atleast_2d(axes)
    if n_cols == 1:
        axes = axes.reshape(-1, 1)

    print(f"\n{'t':>5}{'noise std':>11}{'signal kept':>13}{'x_t std':>10}")
    for j, t in enumerate(ts):
        tt = torch.full((x0.shape[0],), t, dtype=torch.long)
        noise = torch.randn_like(x0)
        x_t = sched.q_sample(x0, tt, noise) if t > 0 else x0.clone()
        ab = float(sched.alpha_bars[t])
        print(f"{t:5d}{(1-ab)**0.5:11.3f}{ab**0.5:13.3f}{float(x_t.std()):10.3f}")
        for i in range(n_rows):
            img = x_t[i, 0].numpy()
            ax = axes[i, j]
            if args.space == "net":
                ax.imshow(img, origin="lower", cmap="gray", vmin=lo, vmax=hi)
            else:
                f = transform.net_to_flux(torch.from_numpy(img)).numpy()
                lw = max(_sig_std(f), 1e-30)
                ax.imshow(f, origin="lower", cmap="gray",
                          norm=AsinhNorm(linear_width=lw, vmin=float(f.min()),
                                         vmax=float(f.max())))
            ax.axis("off")
            if i == 0:
                ax.set_title(f"t={t}\nnoise {(1-ab)**0.5:.2f}", fontsize=9)

    scale = ("fixed grey scale = x0 range (signal really does vanish)"
             if args.space == "net" else "per-panel asinh stretch")
    fig.suptitle(f"forward noising q_sample: x_t = sqrt(abar)*x0 + "
                 f"sqrt(1-abar)*eps   [{args.space} space, {scale}]",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    plt.close(fig)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
