"""
train_sharp_prior.py

Trains the UNCONDITIONAL diffusion prior over SHARP star-field patches that
the DPS deconvolution loop (dps_deconvolve.py) needs -- following the recipe
of Spagnoletti et al. 2024 (arXiv:2411.19158): DDPM, cosine noise schedule,
1000 timesteps, eps-prediction UNet, asinh-stretched data.

Why this replaces flat_cnn_diffusion.py as the prior trainer
------------------------------------------------------------
The flat CNN prior sampled pure noise (samples_out/samples_grid.png). Two
structural reasons:

1. Capacity/architecture: 0.5M params, 41-px receptive field, no global
   context. The paper uses a full UNet; at 64x64 even a modest UNet with
   attention at 16x16 sees the whole patch and has 10-30M params.

2. Dynamic range: the asinh z-space data occupies [z_floor, 1.05] with the
   background at z ~ 0 +- 0.07 -- i.e. data std << 1 while the diffusion
   noise has std 1. At almost every timestep x_t was indistinguishable from
   pure noise, so the reverse chain had nothing to lock onto. Here the
   z-values are affine-mapped to NET space [-1, 1]
   (x_net = 2*(z - z_floor)/(z_ceil - z_floor) - 1) so the signal actually
   spans the range the noise schedule assumes. The (transform, affine)
   constants are stored in the checkpoint; dps_deconvolve.py inverts them
   exactly at the seam to linear flux.

Data: sharp FITS patches (patches/sharp/fits), loaded lazily per item --
the full 47k-patch set does not need to fit in RAM. Scene-level train/val
split (the 7 augmentation variants of a scene never straddle the split).

Usage
-----
    # sanity check first (loss must fall well below 0.05):
    python train_sharp_prior.py --overfit-one-batch

    # full run (GPU strongly recommended; on the cluster):
    python train_sharp_prior.py --epochs 200 --batch-size 64

    # sample from a trained checkpoint to eyeball the prior:
    python train_sharp_prior.py --sample-only --ckpt checkpoints_prior/best.pt
"""

import argparse
import glob
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    from astropy.io import fits
except ImportError:
    sys.exit("astropy is required: pip install astropy")

from astro_transforms import AsinhTransform


# ----------------------------------------------------------------------------
# Scene handling (same convention as train_conditional_diffusion.py)
# ----------------------------------------------------------------------------
_AUG_RE = re.compile(
    r"(_original|_flip_h|_flip_v|_flip_diag|_rot90|_rot180|_rot270)$")


def scene_id(stem: str) -> str:
    return _AUG_RE.sub("", stem)


def scene_split(files, val_frac: float, seed: int):
    by_scene = defaultdict(list)
    for f in files:
        by_scene[scene_id(Path(f).stem)].append(f)
    scenes = sorted(by_scene)
    rng = random.Random(seed)
    rng.shuffle(scenes)
    n_val = max(1, int(round(val_frac * len(scenes))))
    val = [f for s in scenes[:n_val] for f in by_scene[s]]
    train = [f for s in scenes[n_val:] for f in by_scene[s]]
    print(f"[split] {len(scenes) - n_val} train scenes ({len(train)} patches)"
          f" / {n_val} val scenes ({len(val)} patches)")
    return train, val


# ----------------------------------------------------------------------------
# Dataset: lazy FITS -> asinh z -> net space [-1, 1]
# ----------------------------------------------------------------------------
class SharpPatchDataset(Dataset):
    """Yields patches in NET space: x = z/net_scale - 1 (background -> -1,
    std ~0.46 at s=0.20 -- see AsinhTransform.net_scale for why raw z or a
    weak min-max stretch collapses the prior to noise)."""

    def __init__(self, files, transform: AsinhTransform):
        if transform.net_scale is None:
            raise ValueError("transform needs net_scale set (see --net-scale)")
        self.files = files
        self.t = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        with fits.open(self.files[idx], memmap=False) as hdul:
            arr = np.asarray(hdul[0].data, dtype=np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        x = self.t.to_net(arr).astype(np.float32)  # asinh + clip + affine
        return torch.from_numpy(x)[None]           # (1, H, W)


# ----------------------------------------------------------------------------
# Cosine schedule (Nichol & Dhariwal 2021 -- what the paper uses)
# ----------------------------------------------------------------------------
def cosine_alpha_bar(T: int, s: float = 0.008) -> torch.Tensor:
    steps = torch.arange(T + 1, dtype=torch.float64)
    f = torch.cos(((steps / T) + s) / (1 + s) * math.pi / 2) ** 2
    ab = f / f[0]
    betas = (1 - ab[1:] / ab[:-1]).clamp(1e-8, 0.999)
    return torch.cumprod(1.0 - betas, dim=0).float()


# ----------------------------------------------------------------------------
# DDPM UNet: resblocks + GroupNorm + SiLU + FiLM time cond + self-attention
# ----------------------------------------------------------------------------
class TimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.SiLU(),
                                 nn.Linear(4 * dim, 4 * dim))

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0)
                          * torch.arange(half, device=t.device).float() / half)
        args = t.float()[:, None] * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(emb)


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, t_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(32, in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.film = nn.Linear(t_dim, 2 * out_ch)
        self.norm2 = nn.GroupNorm(min(32, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = (nn.Conv2d(in_ch, out_ch, 1)
                     if in_ch != out_ch else nn.Identity())
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x, t_emb):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.film(t_emb).chunk(2, dim=-1)
        h = self.norm2(h) * (1 + scale[:, :, None, None]) \
            + shift[:, :, None, None]
        h = self.conv2(F.silu(h))
        return h + self.skip(x)


class SelfAttention(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.norm = nn.GroupNorm(min(32, ch), ch)
        self.qkv = nn.Conv2d(ch, 3 * ch, 1)
        self.proj = nn.Conv2d(ch, ch, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(B, 3, C, H * W).unbind(1)
        attn = torch.softmax(q.transpose(1, 2) @ k / math.sqrt(C), dim=-1)
        out = (v @ attn.transpose(1, 2)).reshape(B, C, H, W)
        return x + self.proj(out)


class UNetEps(nn.Module):
    """eps-prediction UNet for 64x64 single-channel patches.

    base=64, ch_mult=(1,2,2,4): 64x64@64 -> 32x32@128 -> 16x16@128(attn)
    -> 8x8@256(attn). ~29M params at base 64, ~7M at base 32.
    """

    def __init__(self, base=64, ch_mult=(1, 2, 2, 4), t_dim=128,
                 attn_res=(16, 8), image_size=64, n_res=2):
        super().__init__()
        self.cfg = dict(base=base, ch_mult=list(ch_mult), t_dim=t_dim,
                        attn_res=list(attn_res), image_size=image_size,
                        n_res=n_res)
        self.t_embed = TimeEmbedding(t_dim)
        td = 4 * t_dim
        self.head = nn.Conv2d(1, base, 3, padding=1)

        chs = [base * m for m in ch_mult]
        self.down_blocks = nn.ModuleList()
        self.downs = nn.ModuleList()
        skip_chs = [base]
        ch, res = base, image_size
        for i, out_ch in enumerate(chs):
            blocks = nn.ModuleList()
            for _ in range(n_res):
                blocks.append(ResBlock(ch, out_ch, td))
                if res in attn_res:
                    blocks.append(SelfAttention(out_ch))
                ch = out_ch
                skip_chs.append(ch)
            self.down_blocks.append(blocks)
            if i < len(chs) - 1:
                self.downs.append(nn.Conv2d(ch, ch, 3, stride=2, padding=1))
                skip_chs.append(ch)
                res //= 2

        self.mid1 = ResBlock(ch, ch, td)
        self.mid_attn = SelfAttention(ch)
        self.mid2 = ResBlock(ch, ch, td)

        self.up_blocks = nn.ModuleList()
        self.ups = nn.ModuleList()
        for i, out_ch in reversed(list(enumerate(chs))):
            blocks = nn.ModuleList()
            for _ in range(n_res + 1):
                blocks.append(ResBlock(ch + skip_chs.pop(), out_ch, td))
                if res in attn_res:
                    blocks.append(SelfAttention(out_ch))
                ch = out_ch
            self.up_blocks.append(blocks)
            if i > 0:
                self.ups.append(nn.Upsample(scale_factor=2, mode="nearest"))
                res *= 2

        self.out_norm = nn.GroupNorm(min(32, ch), ch)
        self.out = nn.Conv2d(ch, 1, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, t):
        t_emb = self.t_embed(t)
        h = self.head(x)
        skips = [h]
        for i, blocks in enumerate(self.down_blocks):
            for b in blocks:
                h = b(h, t_emb) if isinstance(b, ResBlock) else b(h)
                if isinstance(b, ResBlock):
                    skips.append(h)
            if i < len(self.downs):
                h = self.downs[i](h)
                skips.append(h)
        h = self.mid2(self.mid_attn(self.mid1(h, t_emb)), t_emb)
        for i, blocks in enumerate(self.up_blocks):
            for b in blocks:
                if isinstance(b, ResBlock):
                    h = b(torch.cat([h, skips.pop()], dim=1), t_emb)
                else:
                    h = b(h)
            if i < len(self.ups):
                h = self.ups[i](h)
        return self.out(F.silu(self.out_norm(h)))


# ----------------------------------------------------------------------------
# EMA
# ----------------------------------------------------------------------------
class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone()
                       for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(),
                                                     alpha=1 - self.decay)
            else:
                self.shadow[k].copy_(v)


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def diffusion_loss(model, x0, alpha_bar, device):
    t = torch.randint(0, alpha_bar.shape[0], (x0.shape[0],), device=device)
    ab = alpha_bar[t][:, None, None, None]
    eps = torch.randn_like(x0)
    x_t = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
    return F.mse_loss(model(x_t, t), eps)


def save_checkpoint(path, model, ema, opt, epoch, transform, args):
    torch.save({
        "epoch": epoch,
        "model_state": model.state_dict(),
        "ema_state": ema.shadow,
        "optimizer_state": opt.state_dict(),
        "arch": model.cfg,
        "diffusion": {"timesteps": args.timesteps, "schedule": "cosine"},
        # everything dps_deconvolve.py needs to cross net <-> z <-> flux:
        # z = ka * x_net + kb  (x_net = z/s - 1  =>  ka = kb = s)
        "transform": transform.to_dict(),
        "net_affine": {"ka": transform.net_scale, "kb": transform.net_scale},
        "args": vars(args),
    }, path)


@torch.no_grad()
def sample_grid(args):
    device = torch.device(args.device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = UNetEps(**ckpt["arch"]).to(device)
    model.load_state_dict(ckpt.get("ema_state", ckpt["model_state"]))
    model.eval()
    T = ckpt["diffusion"]["timesteps"]
    ab = cosine_alpha_bar(T).to(device)
    alphas = torch.cat([ab[:1], ab[1:] / ab[:-1]])
    betas = 1 - alphas

    n = args.n_samples
    size = ckpt["arch"]["image_size"]
    x = torch.randn(n, 1, size, size, device=device)
    for i in reversed(range(T)):
        t = torch.full((n,), i, device=device, dtype=torch.long)
        eps = model(x, t)
        mean = (x - betas[i] / (1 - ab[i]).sqrt() * eps) / alphas[i].sqrt()
        x = mean + (betas[i].sqrt() * torch.randn_like(x) if i > 0 else 0)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = AsinhTransform.from_dict(ckpt["transform"])
    lo, hi = t.net_floor, t.net_ceil
    cols = int(math.ceil(math.sqrt(n)))
    rows = int(math.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2 * cols, 2 * rows))
    imgs = x.clamp(lo, hi).cpu().numpy()
    for i, axi in enumerate(np.atleast_1d(axes).ravel()):
        axi.axis("off")
        if i < n:
            axi.imshow(imgs[i, 0], cmap="gray", origin="lower",
                       vmin=lo, vmax=hi)
    out = os.path.splitext(args.ckpt)[0] + "_samples.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"Saved samples to {out}")


def main():
    ap = argparse.ArgumentParser(
        description="Unconditional DDPM prior on sharp star patches (DPS)")
    ap.add_argument("--sharp-dir", type=Path,
                    default=Path("patches/sharp/fits"))
    ap.add_argument("--transform-json", type=str,
                    default="flat_cnn_stars_transform.json",
                    help="Frozen AsinhTransform constants (reuse the ones the "
                         "rest of the pipeline already shares)")
    ap.add_argument("--net-scale", type=float, default=0.20,
                    help="Net-space affine x = z/s - 1 (background -> -1, "
                         "std ~0.46). Used when the JSON has no net_scale.")
    ap.add_argument("--checkpoint-dir", type=Path,
                    default=Path("checkpoints_prior"))
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--timesteps", type=int, default=1000)
    ap.add_argument("--base", type=int, default=64,
                    help="UNet width (64 -> ~29M params; 32 -> ~7M)")
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--max-patches", type=int, default=None,
                    help="random subsample for local smoke tests")
    ap.add_argument("--overfit-one-batch", action="store_true")
    ap.add_argument("--sanity-steps", type=int, default=2000)
    ap.add_argument("--sample-only", action="store_true")
    ap.add_argument("--ckpt", type=str, default=None)
    ap.add_argument("--n-samples", type=int, default=16)
    ap.add_argument("--device", type=str,
                    default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    if args.sample_only:
        if args.ckpt is None:
            ap.error("--ckpt required with --sample-only")
        sample_grid(args)
        return

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)
    print(f"[setup] device = {device}")

    transform = AsinhTransform.load(args.transform_json)
    if transform.net_scale is None:
        transform.net_scale = args.net_scale
    print(f"[setup] {transform}")

    files = sorted(glob.glob(str(args.sharp_dir / "*.fits")))
    if not files:
        sys.exit(f"no FITS files in {args.sharp_dir}")
    if args.max_patches and len(files) > args.max_patches:
        rng = np.random.default_rng(args.seed)
        files = [files[i] for i in
                 rng.choice(len(files), args.max_patches, replace=False)]
        print(f"[setup] smoke-test subsample: {len(files)} patches")
    train_files, val_files = scene_split(files, args.val_frac, args.seed)

    train_ds = SharpPatchDataset(train_files, transform)
    val_ds = SharpPatchDataset(val_files, transform)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers,
                              pin_memory=(device.type == "cuda"),
                              drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            shuffle=False, num_workers=args.num_workers)

    model = UNetEps(base=args.base).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] UNetEps base={args.base}: {n_params/1e6:.2f}M params")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    ema = EMA(model)
    alpha_bar = cosine_alpha_bar(args.timesteps).to(device)

    if args.overfit_one_batch:
        x0 = next(iter(train_loader)).to(device)
        print(f"[sanity] overfitting one batch of {x0.shape[0]} "
              f"(data range [{x0.min():.2f}, {x0.max():.2f}], "
              f"std {x0.std():.3f})")
        running = None
        for step in range(1, args.sanity_steps + 1):
            opt.zero_grad()
            loss = diffusion_loss(model, x0, alpha_bar, device)
            loss.backward()
            opt.step()
            running = (loss.item() if running is None
                       else 0.98 * running + 0.02 * loss.item())
            if step % 100 == 0:
                print(f"  step {step:5d}  loss(avg) {running:.4f}")
        print("[sanity] PASS" if running < 0.05 else
              "[sanity] not converged -- more steps or check the data")
        return

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, running, n_seen = time.time(), 0.0, 0
        for x0 in train_loader:
            x0 = x0.to(device)
            opt.zero_grad()
            loss = diffusion_loss(model, x0, alpha_bar, device)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update(model)
            running += loss.item() * x0.shape[0]
            n_seen += x0.shape[0]

        model.eval()
        with torch.no_grad():
            v_total, v_n = 0.0, 0
            for x0 in val_loader:
                x0 = x0.to(device)
                v_total += diffusion_loss(model, x0, alpha_bar,
                                          device).item() * x0.shape[0]
                v_n += x0.shape[0]
        train_loss = running / max(n_seen, 1)
        val_loss = v_total / max(v_n, 1)
        print(f"[epoch {epoch:3d}/{args.epochs}] train {train_loss:.5f}  "
              f"val {val_loss:.5f}  ({time.time()-t0:.1f}s)")

        save_checkpoint(args.checkpoint_dir / "last.pt", model, ema, opt,
                        epoch, transform, args)
        if val_loss < best_val:
            best_val = val_loss
            save_checkpoint(args.checkpoint_dir / "best.pt", model, ema, opt,
                            epoch, transform, args)
            print("          -> new best, saved best.pt")

    print(f"[done] best val {best_val:.5f}. Point dps_deconvolve.py at "
          f"{args.checkpoint_dir}/best.pt")


if __name__ == "__main__":
    main()
