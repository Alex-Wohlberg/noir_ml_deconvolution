"""
flat_cnn_diffusion.py

A "flat" (no downsampling) CNN diffusion model for noise prediction,
intended for sparse point-source imagery (deconvolved star fields) where
there is little multi-scale structure for a U-Net to exploit.

Architecture: DnCNN-style residual stack of 3x3 convs at full resolution.
The receptive field is grown with a dilation pyramid instead of pooling,
so sparse bright pixels are never diluted by downsampling. Timestep
conditioning is injected into every block via FiLM (scale + shift derived
from a sinusoidal embedding), matching the conditioning style of the
ddpm_mnist.py scaffold.

Works on two datasets:
  --dataset mnist   : torchvision MNIST, padded 28 -> 32, mapped to [-1, 1]
  --dataset stars   : directory of 64x64 FITS patches (or a single .npy
                      stack), normalized with global SKY/SCALE constants
                      and clipped, then mapped to [-1, 1]

Usage examples:
  # sanity check first (should drive loss to ~0 on one batch)
  python flat_cnn_diffusion.py --dataset mnist --overfit-one-batch

  # full MNIST run
  python flat_cnn_diffusion.py --dataset mnist --epochs 20

  # star patches (FITS directory)
  python flat_cnn_diffusion.py --dataset stars \
      --data-dir /home/alex/noir_ml/mycode/patches/sharp/fits \
      --epochs 100 --out flat_cnn_stars.pt

  # sample from a trained checkpoint
  python flat_cnn_diffusion.py --dataset stars --data-dir ... \
      --sample-only --ckpt flat_cnn_stars.pt
"""

import argparse
import glob
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset

# ----------------------------------------------------------------------------
# Global normalization constants for the star patches (locked-in pipeline
# decisions: data already sky-subtracted, SCALE from 99.9th-percentile audit).
# Keep these identical between training and PnP inference.
# ----------------------------------------------------------------------------
SKY = 0.0
SCALE = 0.7


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ============================================================================
# Timestep embedding
# ============================================================================
def sinusoidal_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """t: (B,) integer timesteps -> (B, dim) embedding."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
    )
    args = t.float()[:, None] * freqs[None, :]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


# ============================================================================
# Model: flat dilated-conv residual stack with FiLM timestep conditioning
# ============================================================================
class FiLMBlock(nn.Module):
    """3x3 conv (dilated) -> GroupNorm -> FiLM(t) -> SiLU, with residual add.

    No spatial resizing anywhere: input and output are (B, C, H, W).
    """

    def __init__(self, channels: int, dilation: int, t_dim: int):
        super().__init__()
        self.conv = nn.Conv2d(
            channels, channels, kernel_size=3, padding=dilation, dilation=dilation
        )
        self.norm = nn.GroupNorm(num_groups=min(8, channels), num_channels=channels)
        # FiLM: per-channel scale and shift from the timestep embedding
        self.film = nn.Linear(t_dim, 2 * channels)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv(x)
        h = self.norm(h)
        scale, shift = self.film(t_emb).chunk(2, dim=-1)
        h = h * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = F.silu(h)
        return x + h


class FlatCNN(nn.Module):
    """Noise-prediction network eps_theta(x_t, t) with no down/upsampling.

    Receptive field with the default dilation pattern [1,2,3,4,4,3,2,1]:
      RF = 1 + 2 * sum(dilations) = 41 pixels
    which comfortably covers local noise statistics and PSF-core-scale
    correlation on 32- or 64-pixel patches without any global mixing.
    """

    def __init__(
        self,
        in_channels: int = 1,
        base: int = 64,
        dilations=(1, 2, 3, 4, 4, 3, 2, 1),
        t_dim: int = 128,
    ):
        super().__init__()
        self.t_dim = t_dim
        self.t_mlp = nn.Sequential(
            nn.Linear(t_dim, t_dim * 2), nn.SiLU(), nn.Linear(t_dim * 2, t_dim)
        )
        self.head = nn.Conv2d(in_channels, base, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList(
            [FiLMBlock(base, d, t_dim) for d in dilations]
        )
        self.tail = nn.Conv2d(base, in_channels, kernel_size=3, padding=1)
        # Zero-init the tail so the model starts by predicting zero noise;
        # stabilizes early training.
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.t_mlp(sinusoidal_embedding(t, self.t_dim))
        h = self.head(x)
        for block in self.blocks:
            h = block(h, t_emb)
        return self.tail(h)  # predicted noise, same shape as x


# ============================================================================
# Diffusion schedule (linear betas, DDPM ancestral sampling)
# ============================================================================
class Schedule:
    def __init__(self, timesteps: int = 300, beta_start: float = 1e-4,
                 beta_end: float = 0.02, device: torch.device = torch.device("cpu")):
        self.timesteps = timesteps
        self.betas = torch.linspace(beta_start, beta_end, timesteps, device=device)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Forward process: x_t = sqrt(abar_t) x0 + sqrt(1 - abar_t) eps."""
        ab = self.alpha_bars[t][:, None, None, None]
        return ab.sqrt() * x0 + (1 - ab).sqrt() * noise

    @torch.no_grad()
    def p_sample_loop(self, model: nn.Module, shape, device: torch.device) -> torch.Tensor:
        """Full reverse process from pure noise (ancestral DDPM sampling)."""
        x = torch.randn(shape, device=device)
        for i in reversed(range(self.timesteps)):
            t = torch.full((shape[0],), i, device=device, dtype=torch.long)
            eps = model(x, t)
            alpha = self.alphas[i]
            ab = self.alpha_bars[i]
            mean = (x - (1 - alpha) / (1 - ab).sqrt() * eps) / alpha.sqrt()
            if i > 0:
                x = mean + self.betas[i].sqrt() * torch.randn_like(x)
            else:
                x = mean
        return x

    @torch.no_grad()
    def denoise_from(self, model: nn.Module, x_t: torch.Tensor, t_start: int) -> torch.Tensor:
        """Iterative reverse diffusion starting from a given x_t at t_start.

        This is the hook the PnP-PGD proximal step will use: noise the
        current iterate to t_start, then run the reverse chain back to 0.
        """
        x = x_t.clone()
        for i in reversed(range(t_start + 1)):
            t = torch.full((x.shape[0],), i, device=x.device, dtype=torch.long)
            eps = model(x, t)
            alpha = self.alphas[i]
            ab = self.alpha_bars[i]
            mean = (x - (1 - alpha) / (1 - ab).sqrt() * eps) / alpha.sqrt()
            if i > 0:
                x = mean + self.betas[i].sqrt() * torch.randn_like(x)
            else:
                x = mean
        return x


# ============================================================================
# Datasets
# ============================================================================
def load_mnist(image_size: int = 32) -> Dataset:
    from torchvision import datasets, transforms

    pad = (image_size - 28) // 2
    tfm = transforms.Compose(
        [
            transforms.Pad(pad),
            transforms.ToTensor(),                      # [0, 1]
            transforms.Normalize(mean=[0.5], std=[0.5]),  # [-1, 1]
        ]
    )
    return datasets.MNIST(root="./mnist_data", train=True, download=True, transform=tfm)


class StarPatchDataset(Dataset):
    """64x64 sharp patches from FITS files (or one .npy stack).

    Normalization is GLOBAL and must match the PnP inference pipeline:
        x_phys -> clip((x_phys - SKY) / SCALE, 0, 1) -> 2x - 1  in [-1, 1]
    The clip at 1.0 is the outlier guard (pathological pixels up to ~1729
    would otherwise crush the real signal, as raw min-max did).
    """

    def __init__(self, data_dir: str, image_size: int = 64):
        self.image_size = image_size
        arrays = []

        npy_files = sorted(glob.glob(os.path.join(data_dir, "*.npy")))
        fits_files = sorted(glob.glob(os.path.join(data_dir, "*.fits")))

        if npy_files and not fits_files:
            for f in npy_files:
                arr = np.load(f)
                if arr.ndim == 2:
                    arr = arr[None]
                arrays.append(arr.astype(np.float32))
        elif fits_files:
            from astropy.io import fits as afits

            for f in fits_files:
                data = afits.getdata(f).astype(np.float32)
                if data.ndim == 2:
                    data = data[None]
                arrays.append(data)
        else:
            raise FileNotFoundError(f"No .fits or .npy files found in {data_dir}")

        stack = np.concatenate(arrays, axis=0)  # (N, H, W)
        if stack.shape[-1] != image_size or stack.shape[-2] != image_size:
            raise ValueError(
                f"Expected {image_size}x{image_size} patches, got {stack.shape[-2:]}"
            )

        # Global normalization -> [-1, 1]
        norm = np.clip((stack - SKY) / SCALE, 0.0, 1.0)
        self.data = torch.from_numpy(norm * 2.0 - 1.0)[:, None, :, :]  # (N,1,H,W)
        print(f"Loaded {self.data.shape[0]} patches from {data_dir}; "
              f"post-norm range [{self.data.min():.3f}, {self.data.max():.3f}]")

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        return self.data[idx], 0  # dummy label to match MNIST's (img, label)


# ============================================================================
# Training
# ============================================================================
def train(args):
    device = get_device()
    print(f"Device: {device}")

    if args.dataset == "mnist":
        image_size = 32
        dataset = load_mnist(image_size)
    else:
        image_size = 64
        dataset = StarPatchDataset(args.data_dir, image_size)

    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, drop_last=True,
    )

    model = FlatCNN(in_channels=1, base=args.base, t_dim=128).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"FlatCNN parameters: {n_params/1e6:.2f}M")

    schedule = Schedule(timesteps=args.timesteps, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    if args.overfit_one_batch:
        # Standard first sanity check: loss should approach ~0.
        x0, _ = next(iter(loader))
        x0 = x0.to(device)
        print("Overfitting one batch...")
        for step in range(args.overfit_steps):
            t = torch.randint(0, schedule.timesteps, (x0.shape[0],), device=device)
            noise = torch.randn_like(x0)
            x_t = schedule.q_sample(x0, t, noise)
            loss = F.mse_loss(model(x_t, t), noise)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 100 == 0 or step == args.overfit_steps - 1:
                print(f"  step {step:5d}  loss {loss.item():.6f}")
        return

    for epoch in range(args.epochs):
        model.train()
        running, n_batches = 0.0, 0
        for x0, _ in loader:
            x0 = x0.to(device)
            t = torch.randint(0, schedule.timesteps, (x0.shape[0],), device=device)
            noise = torch.randn_like(x0)
            x_t = schedule.q_sample(x0, t, noise)
            loss = F.mse_loss(model(x_t, t), noise)
            opt.zero_grad()
            loss.backward()
            opt.step()
            running += loss.item()
            n_batches += 1
        print(f"epoch {epoch+1:3d}/{args.epochs}  mean loss {running/n_batches:.6f}")

        torch.save(
            {
                "model": model.state_dict(),
                "config": {
                    "base": args.base,
                    "timesteps": args.timesteps,
                    "image_size": image_size,
                    "dataset": args.dataset,
                    "sky": SKY,
                    "scale": SCALE,
                },
            },
            args.out,
        )
    print(f"Saved checkpoint to {args.out}")


# ============================================================================
# Sampling / visual sanity check
# ============================================================================
def sample(args):
    device = get_device()
    ckpt = torch.load(args.ckpt, map_location=device)
    cfg = ckpt["config"]
    model = FlatCNN(in_channels=1, base=cfg["base"], t_dim=128).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    schedule = Schedule(timesteps=cfg["timesteps"], device=device)
    n = args.n_samples
    imgs = schedule.p_sample_loop(model, (n, 1, cfg["image_size"], cfg["image_size"]), device)
    imgs = imgs.clamp(-1, 1).cpu().numpy()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = int(math.ceil(math.sqrt(n)))
    rows = int(math.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2 * cols, 2 * rows))
    axes = np.atleast_1d(axes).ravel()
    for i in range(len(axes)):
        axes[i].axis("off")
        if i < n:
            axes[i].imshow(imgs[i, 0], cmap="gray", origin="lower",
                           vmin=-1, vmax=1)
    out_png = os.path.splitext(args.ckpt)[0] + "_samples.png"
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    print(f"Saved samples to {out_png}")


# ============================================================================
# Entry point
# ============================================================================
def main():
    p = argparse.ArgumentParser(description="Flat CNN diffusion model")
    p.add_argument("--dataset", choices=["mnist", "stars"], required=True)
    p.add_argument("--data-dir", type=str, default=None,
                   help="Directory of .fits or .npy patches (stars only)")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--base", type=int, default=64, help="Channel width")
    p.add_argument("--timesteps", type=int, default=300)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--out", type=str, default="flat_cnn_diffusion.pt")
    p.add_argument("--overfit-one-batch", action="store_true",
                   help="Sanity check: overfit a single batch")
    p.add_argument("--overfit-steps", type=int, default=1000)
    p.add_argument("--sample-only", action="store_true")
    p.add_argument("--ckpt", type=str, default=None)
    p.add_argument("--n-samples", type=int, default=16)
    args = p.parse_args()

    if args.dataset == "stars" and args.data_dir is None and not args.sample_only:
        p.error("--data-dir is required for --dataset stars")
    if args.sample_only:
        if args.ckpt is None:
            p.error("--ckpt is required with --sample-only")
        sample(args)
    else:
        train(args)


if __name__ == "__main__":
    main()