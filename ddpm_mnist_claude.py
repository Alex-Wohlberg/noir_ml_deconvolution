"""
Minimal from-scratch DDPM on MNIST.

Everything is hand-built: the U-Net, the noise schedule, the forward noising,
the training loss, and the sampling loop. No denoising_diffusion_pytorch.
The point is to SEE the machinery and verify it works (recognizable digit
samples), then later swap MNIST -> your FITS patches with minimal changes.

The structure deliberately mirrors your astro pipeline:
  - data normalized to [-1, 1]                 (same as SKY/SCALE step)
  - schedule defined ONCE, shared train+sample (same coupling you'll need
                                                 between training and the PnP
                                                 sigma_to_t wrapper)
  - EMA-free here for simplicity; add it back for the real run

Run:  python ddpm_mnist.py
Outputs: samples_epochXX.png  (a grid of generated digits each epoch)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import make_grid, save_image

# ----------------------------------------------------------------------------
# device (same agnostic pattern as your astro script)
# ----------------------------------------------------------------------------
device = ('cuda' if torch.cuda.is_available()
          else 'mps' if torch.backends.mps.is_available()
          else 'cpu')
print('using device:', device)

# ----------------------------------------------------------------------------
# 1. NOISE SCHEDULE  -- defined ONCE, used by both training and sampling.
#    This is the part that must stay consistent across train/inference.
#    A linear beta schedule from beta_1 .. beta_T. From it we precompute
#    alphas and their cumulative product (alpha-bar), which let us jump to
#    any timestep t in closed form.
# ----------------------------------------------------------------------------
class Schedule:
    def __init__(self, timesteps=300, beta_start=1e-4, beta_end=0.02, device='cpu'):
        self.T = timesteps
        betas = torch.linspace(beta_start, beta_end, timesteps, device=device)
        alphas = 1.0 - betas
        abar = torch.cumprod(alphas, dim=0)            # alpha-bar_t
        self.betas = betas
        self.alphas = alphas
        self.abar = abar
        # convenience tensors used in the formulas below
        self.sqrt_abar = torch.sqrt(abar)              # for q(x_t | x_0)
        self.sqrt_one_minus_abar = torch.sqrt(1 - abar)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / alphas)
        # posterior variance used when sampling
        abar_prev = F.pad(abar[:-1], (1, 0), value=1.0)
        self.posterior_var = betas * (1 - abar_prev) / (1 - abar)

    def q_sample(self, x0, t, noise):
        """Forward process: add noise to x0 to get x_t in one shot."""
        a = self.sqrt_abar[t].view(-1, 1, 1, 1)
        b = self.sqrt_one_minus_abar[t].view(-1, 1, 1, 1)
        return a * x0 + b * noise                       # the closed-form q(x_t|x_0)


# ----------------------------------------------------------------------------
# 2. TIMESTEP EMBEDDING  -- the model must know WHICH noise level it's seeing.
#    Standard sinusoidal embedding (same idea as positional encodings),
#    projected through a small MLP and injected into each ResBlock.
# ----------------------------------------------------------------------------
def sinusoidal_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / (half - 1))
    args = t[:, None].float() * freqs[None, :]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


# ----------------------------------------------------------------------------
# 3. U-NET  -- small on purpose: 3 levels (32 -> 16 -> 8), GroupNorm + SiLU,
#    one ResBlock per level, time embedding added in each block. This is
#    enough capacity to learn MNIST and sample clean digits, while staying
#    fast on CPU.
# ----------------------------------------------------------------------------
class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, t_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time_proj = nn.Linear(t_dim, out_ch)       # inject timestep info
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(F.silu(t_emb))[:, :, None, None]   # broadcast over H,W
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class UNet(nn.Module):
    def __init__(self, base=32, t_dim=128):
        super().__init__()
        self.t_dim = t_dim
        self.t_mlp = nn.Sequential(
            nn.Linear(t_dim, t_dim), nn.SiLU(), nn.Linear(t_dim, t_dim))

        self.in_conv = nn.Conv2d(1, base, 3, padding=1)

        # encoder
        self.down1 = ResBlock(base,     base,     t_dim)
        self.down2 = ResBlock(base,     base * 2, t_dim)
        self.down3 = ResBlock(base * 2, base * 4, t_dim)
        self.pool = nn.AvgPool2d(2)

        # bottleneck
        self.mid = ResBlock(base * 4, base * 4, t_dim)

        # decoder (channels double because of skip concatenation)
        self.up3 = ResBlock(base * 4 + base * 4, base * 2, t_dim)
        self.up2 = ResBlock(base * 2 + base * 2, base,     t_dim)
        self.up1 = ResBlock(base + base,         base,     t_dim)
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')

        self.out_norm = nn.GroupNorm(8, base)
        self.out_conv = nn.Conv2d(base, 1, 3, padding=1)

    def forward(self, x, t):
        t_emb = self.t_mlp(sinusoidal_embedding(t, self.t_dim))

        x0 = self.in_conv(x)            # (B, base, 32, 32)
        d1 = self.down1(x0, t_emb)      # 32x32, base
        d2 = self.down2(self.pool(d1), t_emb)   # 16x16, base*2
        d3 = self.down3(self.pool(d2), t_emb)   # 8x8,   base*4

        m = self.mid(d3, t_emb)         # 8x8, base*4

        u3 = self.up3(torch.cat([m, d3], 1), t_emb)             # 8x8 -> base*2
        u2 = self.up2(torch.cat([self.upsample(u3), d2], 1), t_emb)  # 16x16 -> base
        u1 = self.up1(torch.cat([self.upsample(u2), d1], 1), t_emb)  # 32x32 -> base

        return self.out_conv(F.silu(self.out_norm(u1)))   # predicted noise


# ----------------------------------------------------------------------------
# 4. SAMPLING  -- the reverse process. Start from pure noise at t=T-1 and
#    walk back to t=0, at each step removing the model's predicted noise and
#    adding a little back (except the final step). This is plain DDPM ancestral
#    sampling -- slow but simple and easy to understand.
# ----------------------------------------------------------------------------
@torch.no_grad()
def sample(model, sched, n=64, size=32):
    model.eval()
    x = torch.randn(n, 1, size, size, device=device)      # x_T ~ N(0, I)
    for i in reversed(range(sched.T)):
        t = torch.full((n,), i, device=device, dtype=torch.long)
        eps = model(x, t)                                  # predicted noise
        coef = sched.betas[i] / sched.sqrt_one_minus_abar[i]
        mean = sched.sqrt_recip_alphas[i] * (x - coef * eps)
        if i > 0:
            noise = torch.randn_like(x)
            x = mean + torch.sqrt(sched.posterior_var[i]) * noise
        else:
            x = mean                                       # last step: no noise
    model.train()
    return x.clamp(-1, 1)


# ----------------------------------------------------------------------------
# 5. DATA  -- MNIST, resized 28 -> 32 (divisible by 8 for the 3-level U-Net),
#    normalized to [-1, 1] exactly like your astro patches.
# ----------------------------------------------------------------------------
tf = transforms.Compose([
    transforms.Resize(32),
    transforms.ToTensor(),                  # -> [0,1], shape (1,32,32)
    transforms.Normalize((0.5,), (0.5,)),   # -> [-1,1]
])
train_ds = datasets.MNIST('./data', train=True, download=True, transform=tf)
dl = DataLoader(train_ds, batch_size=128, shuffle=True,
                num_workers=2, drop_last=True)


# ----------------------------------------------------------------------------
# 6. TRAIN
# ----------------------------------------------------------------------------
def main():
    sched = Schedule(timesteps=300, device=device)
    model = UNet(base=32).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=2e-4)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'model ready: {n_params/1e6:.2f}M params')

    epochs = 5                       # enough to get recognizable digits
    for epoch in range(epochs):
        running = 0.0
        for step, (x0, _) in enumerate(dl):          # discard the label
            x0 = x0.to(device)
            b = x0.size(0)

            # pick a random timestep per image, make noise, corrupt, predict
            t = torch.randint(0, sched.T, (b,), device=device)
            noise = torch.randn_like(x0)
            xt = sched.q_sample(x0, t, noise)
            pred = model(xt, t)
            loss = F.mse_loss(pred, noise)            # predict the noise added

            opt.zero_grad()
            loss.backward()
            opt.step()

            running += loss.item()
            if step % 100 == 0:
                print(f'epoch {epoch} step {step}/{len(dl)} loss {loss.item():.4f}')

        print(f'== epoch {epoch} done, avg loss {running/len(dl):.4f} ==')

        # sample a grid and save so you can watch quality improve each epoch
        imgs = sample(model, sched, n=64)
        grid = make_grid((imgs + 1) / 2, nrow=8)      # back to [0,1] for saving
        save_image(grid, f'samples_epoch{epoch:02d}.png')
        print(f'   wrote samples_epoch{epoch:02d}.png')

    torch.save(model.state_dict(), 'ddpm_mnist.pt')
    print('saved ddpm_mnist.pt')


if __name__ == '__main__':
    main()