"""
run_cond_transfer.py

Run a conditional diffusion checkpoint as a pure sampler on a dataset it was
NOT trained on, then plot every panel on one shared stretch.

Two things cond_sample_npy.py cannot do, and both matter here:

  1. It feeds the target dataset's stored z straight into the network. That is
     only valid when the checkpoint and the dataset share a normalization. For a
     foreign dataset the observed patch has to be decoded to physical flux with
     the DATASET's norm and re-encoded with the CHECKPOINT's observed norm, or
     the network sees a differently-stretched input and the run means nothing.

  2. Its figure autoscales every panel independently. Against a target that is
     96% exact zeros, the truth panel's scale is set by the sources and the
     sample panel's scale is set by the residual background jitter -- so a
     sample whose flux and sharpness are correct still renders as static. Every
     panel here shares the truth's asinh stretch.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from red_pnp_deconvolve import TorchNorm, load_checkpoint, parse_indices
from train_conditional_diffusion import cosine_alpha_bar
from cond_sample_npy import sample, find_peaks, concentration


def asinh_show(ax, img, title, vmax, beta):
    """Shared asinh display stretch, fixed by the truth, zero pinned to zero."""
    s = np.arcsinh(img / beta) / np.arcsinh(vmax / beta)
    ax.imshow(s, cmap="gray", vmin=0.0, vmax=1.0, origin="lower")
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--split", choices=["val", "train"], default="val")
    p.add_argument("--indices", default="0:6")
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--eta", type=float, default=1.0)
    p.add_argument("--n-draws", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--reencode", action="store_true",
                   help="decode the observed patch with the data dir's norm and "
                        "re-encode with the checkpoint's -- required whenever "
                        "the two norms differ")
    p.add_argument("--title", default="")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, T, ck = load_checkpoint(args.ckpt, device, weights="ema")
    alpha_bar = cosine_alpha_bar(T).to(device)

    ck_norm = ck["dataset_norm"]
    ds_norm = json.loads((args.data_dir / "norm.json").read_text())
    ck_obs, ck_ideal = TorchNorm(ck_norm["observed"]), TorchNorm(ck_norm["ideal"])
    ds_obs, ds_ideal = TorchNorm(ds_norm["observed"]), TorchNorm(ds_norm["ideal"])

    print("[norm] checkpoint observed:", ck_norm["observed"])
    print("[norm] dataset    observed:", ds_norm["observed"])
    print("[norm] checkpoint ideal   :", ck_norm["ideal"])
    print("[norm] dataset    ideal   :", ds_norm["ideal"])

    observed = np.load(args.data_dir / f"{args.split}_observed.npy")
    ideal = np.load(args.data_dir / f"{args.split}_ideal.npy")
    idx = parse_indices(args.indices, len(observed))
    obs_z_ds = torch.from_numpy(observed[idx]).float().to(device)
    truth_z_ds = torch.from_numpy(ideal[idx]).float().to(device)

    # truth stays in the DATASET's flux units -- that is what the model must match
    truth = ds_ideal.inverse(truth_z_ds).cpu().numpy()[:, 0]
    y_phys = ds_obs.inverse(obs_z_ds).cpu().numpy()[:, 0]

    if args.reencode:
        y_z = ck_obs.forward(ds_obs.inverse(obs_z_ds)).float()
        print("[input] re-encoded into the checkpoint's observed domain: "
              f"z range {y_z.min():.4f} .. {y_z.max():.4f} "
              f"(checkpoint train range ~0.001 .. 1.0)")
    else:
        y_z = obs_z_ds

    draws = []
    for d in range(args.n_draws):
        gen = torch.Generator(device=device).manual_seed(args.seed + d)
        z0 = sample(model, y_z, alpha_bar, args.steps, args.eta, 1.0,
                    float(ck.get("p_uncond") or 0.0) > 0, gen)
        # decode with the CHECKPOINT's ideal norm -- the model speaks that domain
        x = ck_ideal.inverse(z0).cpu().numpy()[:, 0]
        draws.append(x)
        print(f"  draw {d}: flux/truth={x.sum()/truth.sum():.4f} "
              f"max={x.max():.4f} (truth {truth.max():.4f})", flush=True)
    draws = np.stack(draws)

    peaks = find_peaks(truth)
    empty = truth == 0
    print(f"\n[metrics] {len(peaks)} true sources; truth is "
          f"{100*empty.mean():.2f}% exact zero")
    for nm, img in ([("truth", truth), ("observed", y_phys)]
                    + [(f"draw {d}", draws[d]) for d in range(args.n_draws)]
                    + [("draw mean", draws.mean(0))]):
        bg = img[empty] if empty.any() else np.array([np.nan])
        print(f"  {nm:<10} conc={concentration(img, peaks):.3f} "
              f"flux/truth={img.sum()/truth.sum():7.3f} "
              f"empty-sky std={bg.std():.4g} neg-frac={(img < 0).mean():.3f}")

    # ---- figure on ONE shared asinh stretch, set by the truth ----
    beta = max(np.median(truth[~empty]) if (~empty).any() else 1e-3, 1e-9)
    vmax = float(np.percentile(truth, 99.99))
    nshow = min(len(idx), 6)
    ncol = 2 + args.n_draws
    fig, ax = plt.subplots(nshow, ncol, figsize=(3.1 * ncol, 3.3 * nshow),
                           squeeze=False)
    for b in range(nshow):
        asinh_show(ax[b, 0], y_phys[b] - np.median(y_phys[b]),
                   f"observed (idx {idx[b]})", vmax, beta)
        for d in range(args.n_draws):
            asinh_show(ax[b, 1 + d], draws[d, b], f"sample {d}", vmax, beta)
        asinh_show(ax[b, ncol - 1], truth[b], "ideal (truth)", vmax, beta)
    fig.suptitle(f"{args.title}   shared asinh stretch: beta={beta:.4g} "
                 f"vmax={vmax:.4g}", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    out = args.out_dir / "samples_shared.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    np.save(args.out_dir / "draws.npy", draws.astype(np.float32))
    np.save(args.out_dir / "truth.npy", truth.astype(np.float32))
    np.save(args.out_dir / "observed.npy", y_phys.astype(np.float32))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
