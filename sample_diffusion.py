"""
sample_diffusion.py -- unconditional sampling from the trained flat-CNN diffusion model.

What this does, in plain terms:
  1. Creates a batch of pure random-noise images (the "static" the model starts from).
  2. Runs the reverse diffusion loop: at each timestep the model predicts the noise
     and a little of it is removed, gradually turning static into a star patch.
  3. Saves the final samples, a display grid, and snapshots of the denoising
     trajectory so you can watch noise turn into stars.

The script reads the model configuration (base channels, timesteps, image size,
and the AsinhTransform constants) directly from the checkpoint's 'config' dict,
so you do NOT need to pass --base or --timesteps -- it just works with whatever
you trained. CLI flags exist only as overrides for old checkpoints without a
config dict.

Samples come out in MODEL SPACE -- the asinh z-space the denoiser trained in
(z = asinh(x/b)/A), NOT linear flux. Fine for judging "does it look like a star
field?": what matters is morphology (point sources on flat background).

Run from ~/noir_ml/mycode:

    python sample_diffusion.py --checkpoint flat_cnn_stars.pt --n 16

Optional: --real patches_dir_or_file.npy adds a side-by-side grid of real sharp
patches (display asinh stretch only) for eyeballing morphology.
"""

import argparse
import gc
import os

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from flat_cnn_diffusion import FlatCNN, Schedule


# ----------------------------------------------------------------------------
# Checkpoint loading
# ----------------------------------------------------------------------------
def load_checkpoint(path):
    """Return (state_dict, config_or_None) from a .pt file.

    Your training script saves {'model': state_dict, 'config': {...}}. This
    also tolerates a raw state_dict (config comes back None and CLI flags
    are used instead) and strips 'module.' / 'ema_model.' prefixes.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    config = None
    if isinstance(ckpt, dict) and "config" in ckpt:
        config = ckpt["config"]
    if isinstance(ckpt, dict) and not any(torch.is_tensor(v) for v in ckpt.values()):
        for key in ("ema", "ema_model", "model", "model_state_dict", "state_dict"):
            if key in ckpt:
                ckpt = ckpt[key]
                break
        else:
            raise KeyError(
                f"No model weights found in checkpoint. Top-level keys: {list(ckpt.keys())}"
            )
    cleaned = {}
    for k, v in ckpt.items():
        for prefix in ("module.", "ema_model."):
            if k.startswith(prefix):
                k = k[len(prefix):]
        cleaned[k] = v
    return cleaned, config


# ----------------------------------------------------------------------------
# Sampling with trajectory snapshots
# ----------------------------------------------------------------------------
@torch.no_grad()
def sample_with_frames(sched, model, shape, device, n_frames=8):
    """Full reverse process from pure noise, keeping snapshots of sample 0.

    Same ancestral DDPM math as Schedule.p_sample_loop, unrolled here so we
    can grab intermediate frames along the way.
    """
    T = sched.timesteps
    frame_ts = set(np.linspace(T - 1, 0, n_frames, dtype=int).tolist())

    x = torch.randn(shape, device=device)
    initial_noise = x[0, 0].clone().cpu().numpy()
    frames = []
    for i in reversed(range(T)):
        t = torch.full((shape[0],), i, device=device, dtype=torch.long)
        eps = model(x, t)
        alpha = sched.alphas[i]
        ab = sched.alpha_bars[i]
        mean = (x - (1 - alpha) / (1 - ab).sqrt() * eps) / alpha.sqrt()
        if i > 0:
            x = mean + sched.betas[i].sqrt() * torch.randn_like(x)
        else:
            x = mean
        if i in frame_ts:
            frames.append((i, x[0, 0].clone().cpu().numpy()))
    return x.cpu(), initial_noise, frames


# ----------------------------------------------------------------------------
# Display helpers
# ----------------------------------------------------------------------------
def stretch(img, lo_pct=1.0, hi_pct=99.5):
    """Linear 1st-99.5th percentile stretch (your show() default)."""
    lo, hi = np.percentile(img, [lo_pct, hi_pct])
    if hi <= lo:
        hi = lo + 1e-8
    return np.clip((img - lo) / (hi - lo), 0, 1)


def save_grid(images, path, title, ncols=4, vrange=None):
    n = len(images)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.6 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for i, img in enumerate(images):
        if vrange is not None:
            axes[i].imshow(img, cmap="gray", origin="lower",
                           vmin=vrange[0], vmax=vrange[1])
        else:
            axes[i].imshow(stretch(img), cmap="gray", origin="lower")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"[saved] {path}")


def save_trajectory(initial_noise, frames, path):
    panels = [("pure noise", initial_noise)] + [(f"t = {t}", f) for t, f in frames]
    fig, axes = plt.subplots(1, len(panels), figsize=(2.4 * len(panels), 2.8))
    for ax, (label, img) in zip(np.atleast_1d(axes), panels):
        ax.imshow(stretch(img), cmap="gray", origin="lower")
        ax.set_title(label, fontsize=9)
        ax.axis("off")
    fig.suptitle("Reverse diffusion: one sample, noise \u2192 stars")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"[saved] {path}")


# ----------------------------------------------------------------------------
# Quick "does it contain star-like sources?" check
# ----------------------------------------------------------------------------
def quick_source_count(samples):
    """Rough per-sample point-source count with DAOStarFinder, if available.

    Sanity signal only, not photometry: are there compact peaks at all,
    and roughly how many? Skips quietly if photutils isn't installed.
    """
    try:
        from photutils.detection import DAOStarFinder
        from astropy.stats import sigma_clipped_stats
    except ImportError:
        print("[sources] photutils/astropy not available -- skipping source counts")
        return
    counts = []
    for img in samples:
        _, median, std = sigma_clipped_stats(img, sigma=3.0)
        finder = DAOStarFinder(fwhm=3.0, threshold=5.0 * std)
        tbl = finder(img - median)
        counts.append(0 if tbl is None else len(tbl))
    counts = np.array(counts)
    print(f"[sources] DAOStarFinder (fwhm=3, 5-sigma) per-sample counts: {counts.tolist()}")
    print(f"[sources] mean {counts.mean():.1f}, min {counts.min()}, max {counts.max()}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="Trained .pt from flat_cnn_diffusion.py")
    p.add_argument("--n", type=int, default=16, help="Number of samples to generate")
    p.add_argument("--frames", type=int, default=8, help="Trajectory snapshots to save")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--real", default=None,
                   help="Optional .npy stack of real sharp patches for a comparison grid")
    p.add_argument("--outdir", default="samples_out")
    # Fallbacks only -- ignored when the checkpoint carries a config dict
    p.add_argument("--base", type=int, default=None,
                   help="Override channel width (only needed for config-less checkpoints)")
    p.add_argument("--timesteps", type=int, default=None,
                   help="Override timesteps (only needed for config-less checkpoints)")
    p.add_argument("--size", type=int, default=None,
                   help="Override patch size (only needed for config-less checkpoints)")
    args = p.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    state, config = load_checkpoint(args.checkpoint)

    if config is not None:
        base = config["base"]
        timesteps = config["timesteps"]
        size = config["image_size"]
        tdict = config.get("transform")
        print(f"[config] from checkpoint: base={base}, timesteps={timesteps}, "
              f"image_size={size}, dataset={config.get('dataset')}")
        if args.base or args.timesteps or args.size:
            print("[config] note: checkpoint config takes priority; "
                  "--base/--timesteps/--size overrides ignored")
    else:
        # Old/bare checkpoint: fall back to CLI flags
        base = args.base or 64
        timesteps = args.timesteps or 300
        size = args.size or 64
        tdict = None
        print(f"[config] no config in checkpoint; using base={base}, "
              f"timesteps={timesteps}, size={size} from CLI/defaults")

    model = FlatCNN(in_channels=1, base=base, t_dim=128).to(device)
    model.load_state_dict(state)
    model.eval()
    n_params = sum(q.numel() for q in model.parameters()) / 1e6
    print(f"[setup] device={device}, loaded {args.checkpoint} ({n_params:.2f} M params)")

    sched = Schedule(timesteps=timesteps, device=device)

    shape = (args.n, 1, size, size)
    print(f"[sample] generating {args.n} samples of {size}x{size} "
          f"over {timesteps} reverse steps...")
    x, initial_noise, frames = sample_with_frames(sched, model, shape, device,
                                                  n_frames=args.frames)
    samples = x[:, 0].numpy().astype(np.float32)

    # Clamp to the trained MODEL-space range, same as
    # flat_cnn_diffusion.sample(): the model output isn't intrinsically
    # bounded, and anything outside it is off the training distribution.
    # For net_scale checkpoints the model space is net units
    # [net_floor, net_ceil] ~ [-1.96, 4.25]; for legacy raw-z checkpoints
    # it is [z_floor, z_ceil]. from_dict + net_floor/net_ceil handle both.
    if tdict is not None and "z_floor" in tdict and "z_ceil" in tdict:
        from astro_transforms import AsinhTransform
        _t = AsinhTransform.from_dict(tdict)
        lo, hi = _t.net_floor, _t.net_ceil
        space = "net" if _t.net_scale is not None else "z"
        clipped = ((samples < lo) | (samples > hi)).mean()
        samples = np.clip(samples, lo, hi)
        print(f"[range] clamped to trained {space}-range [{lo:.3f}, {hi:.3f}] "
              f"({clipped:.2%} of pixels were outside it)")
        vrange = (lo, hi)
    else:
        vrange = None

    npy_path = os.path.join(args.outdir, "generated_samples.npy")
    np.save(npy_path, samples)
    print(f"[saved] {npy_path}  (asinh z-space, shape {samples.shape})")

    # Basic statistics -- a healthy star-field sample should be mostly flat
    # background with a small fraction of bright pixels
    print(f"[stats] pixel mean {samples.mean():.3f}, std {samples.std():.3f}, "
          f"min {samples.min():.3f}, max {samples.max():.3f}")
    bright_frac = (samples > samples.mean() + 3 * samples.std()).mean()
    print(f"[stats] fraction of pixels >3 sigma above mean: {bright_frac:.4f} "
          "(sparse point sources should make this small but nonzero)")

    quick_source_count(samples)

    # Two views: fixed z-range (honest absolute brightness across samples)
    # and per-panel percentile stretch (best for seeing faint structure)
    save_grid(list(samples), os.path.join(args.outdir, "samples_grid.png"),
              "Generated samples (per-panel 1-99.5% stretch)")
    if vrange is not None:
        save_grid(list(samples), os.path.join(args.outdir, "samples_grid_fixed_range.png"),
                  f"Generated samples (fixed z-range [{vrange[0]:.2f}, {vrange[1]:.2f}])",
                  vrange=vrange)

    if frames:
        save_trajectory(initial_noise, frames, os.path.join(args.outdir, "trajectory.png"))

    if args.real is not None:
        real = np.load(args.real)
        if real.ndim == 4:
            real = real[:, 0]
        # Display-only asinh stretch so faint structure is visible; not the
        # training transform, just a visual aid for comparing morphology.
        real_disp = np.arcsinh(real / (np.percentile(np.abs(real), 50) + 1e-12))
        idx = np.random.choice(len(real_disp), size=min(args.n, len(real_disp)),
                               replace=False)
        save_grid([real_disp[i] for i in idx],
                  os.path.join(args.outdir, "real_patches_grid.png"),
                  "Real sharp patches (display asinh stretch) -- compare morphology")

    del model, x
    gc.collect()
    print("[done] open the PNGs in", args.outdir)


if __name__ == "__main__":
    main()