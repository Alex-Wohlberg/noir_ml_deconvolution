"""
Test a trained DDPM by denoising a specific image.

Loads one MNIST digit, manually adds noise at several levels, denoises each
with the trained network, and plots:  original | noised | one-step | iterative.

Matches ddpm_mnist.py (classes UNet, Schedule) -> the file that made ddpm_mnist.pt.

Usage:
  python test_denoise.py                          # defaults to ddpm_mnist.pt
  python test_denoise.py --weights ddpm_mnist.pt
"""

import argparse
import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms

from ddpm_mnist_claude import UNet, Schedule            # the scaffold that made ddpm_mnist.pt
from MINST_basic_train import DiffusionConfig, Diffusion  # my training scaffold
device = ('cuda' if torch.cuda.is_available()
          else 'mps' if torch.backends.mps.is_available() else 'cpu')
# "
# @torch.no_grad()
# def one_step_denoise(model, sched, x_t, t):
#     """Predict the noise at level t and subtract it -> estimate of clean image.
#        x0_hat = (x_t - sqrt(1-abar_t) * eps_pred) / sqrt(abar_t)"""
#     t_b = torch.full((x_t.size(0),), t, device=device, dtype=torch.long)
#     eps_pred = model(x_t, t_b)
#     abar = sched.abar[t]
#     return (x_t - torch.sqrt(1 - abar) * eps_pred) / torch.sqrt(abar)


# @torch.no_grad()
# def iterative_denoise(model, sched, x_t, t_start):
#     """Run the reverse loop from t_start back to 0, seeded with our noised image.
#        Mirrors the sampling math in ddpm_mnist.py's sample()."""
#     x = x_t.clone()
#     for i in reversed(range(t_start + 1)):
#         t_b = torch.full((x.size(0),), i, device=device, dtype=torch.long)
#         eps = model(x, t_b)
#         coef = sched.betas[i] / sched.sqrt_one_minus_abar[i]
#         mean = sched.sqrt_recip_alphas[i] * (x - coef * eps)
#         if i > 0:
#             x = mean + torch.sqrt(sched.posterior_var[i]) * torch.randn_like(x)
#         else:
#             x = mean
#     return x
# 

@torch.no_grad()
def one_step_denoise(diffusion, x_t, t):
    """Predict the noise at level t and subtract it -> estimate of clean image.
       x0_hat = (x_t - sqrt(1-abar_t) * eps_pred) / sqrt(abar_t)
       Adapted for diffusion_min.py: schedule lives inside the Diffusion object."""
    device = diffusion.config.device
    t_b = torch.full((x_t.size(0),), t, device=device, dtype=torch.long)
    eps_pred = diffusion.model(x_t, t_b)              # forward is via .model
    abar = diffusion.alpha_hat[t]                     # this file calls it alpha_hat
    return (x_t - torch.sqrt(1 - abar) * eps_pred) / torch.sqrt(abar)


@torch.no_grad()
def iterative_denoise(diffusion, x_t, t_start):
    """Run the reverse loop from t_start back toward 0, seeded with our noised image.
       Mirrors the sampling math in diffusion_min.py's Diffusion.sample()."""
    device = diffusion.config.device
    x = x_t.clone()
    # this file's sample() loops down to i=1 (not 0) and adds noise while i>1
    for i in reversed(range(1, t_start + 1)):
        t_b = torch.full((x.size(0),), i, device=device, dtype=torch.long)
        eps = diffusion.model(x, t_b)

        alpha     = diffusion.alpha[i]
        alpha_hat = diffusion.alpha_hat[i]
        beta      = diffusion.beta[i]

        # posterior mean, same expression as Diffusion.sample()
        mean = (1 / torch.sqrt(alpha)) * (x - ((1 - alpha) / torch.sqrt(1 - alpha_hat)) * eps)

        if i > 1:
            x = mean + torch.sqrt(beta) * torch.randn_like(x)
        else:
            x = mean
    return x
def disp(t):
    """tensor in [-1,1] -> numpy [0,1] for plotting."""
    return ((t.squeeze().cpu().numpy() + 1) / 2).clip(0, 1)


def main1():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', default='ddpm_mnist.pt')
    ap.add_argument('--size', type=int, default=32, help='image size the model trained on')
    ap.add_argument('--timesteps', type=int, default=300, help='must match training')
    ap.add_argument('--index', type=int, default=7, help='which MNIST image to use')
    args = ap.parse_args()

    # --- rebuild the architecture and load the trained weights ---
    sched = Schedule(timesteps=args.timesteps, device=device)
    model = UNet(base=32).to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.eval()
    print(f'loaded {args.weights}')

    # --- grab one real image ---
    tf = transforms.Compose([
        transforms.Resize(args.size),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    ds = datasets.MNIST('./data', train=True, download=True, transform=tf)
    x0 = ds[args.index][0][None].to(device)       # one image -> (1,1,size,size), in [-1,1]

    # --- noise levels to test (timestep indices) ---
    T = sched.T
    levels = [int(T * f) for f in (0.2, 0.5, 0.8)]

    fig, axes = plt.subplots(len(levels), 4, figsize=(9, 2.5 * len(levels)))
    titles = ['original', 'noised', 'one-step\ndenoise', 'iterative\ndenoise']

    for row, t in enumerate(levels):
        # manually noise the image to exactly level t
        abar = sched.abar[t]
        eps = torch.randn_like(x0)
        x_t = torch.sqrt(abar) * x0 + torch.sqrt(1 - abar) * eps

        x_one = one_step_denoise(model, sched, x_t, t)
        x_iter = iterative_denoise(model, sched, x_t, t)

        for col, im in enumerate([x0, x_t, x_one, x_iter]):
            ax = axes[row, col]
            ax.imshow(disp(im), cmap='gray')
            ax.set_xticks([]); ax.set_yticks([])
            if row == 0:
                ax.set_title(titles[col], fontsize=11)
            if col == 0:
                ax.set_ylabel(f't = {t}/{T}', fontsize=10)

    plt.suptitle('DDPM denoising a specific image', y=1.0)
    plt.tight_layout()
    plt.savefig('test_denoise.png', dpi=130, bbox_inches='tight')
    print('wrote test_denoise.png')


def main2():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', default='mnist_ddpm_final.pt')   # what train() saves
    ap.add_argument('--size', type=int, default=32, help='image size the model trained on')
    ap.add_argument('--timesteps', type=int, default=300, help='must match training')
    ap.add_argument('--index', type=int, default=7, help='which MNIST image to use')
    args = ap.parse_args()

    # --- rebuild the architecture and load the trained weights ---
    cfg = DiffusionConfig(image_size=args.size, timesteps=args.timesteps)
    diffusion = Diffusion(cfg)
    diffusion.model.load_state_dict(torch.load(args.weights, map_location=cfg.device))
    diffusion.model.eval()
    device = cfg.device
    print(f'loaded {args.weights}')

    # --- grab one real image ---
    tf = transforms.Compose([
        transforms.Resize(args.size),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    ds = datasets.MNIST('./data', train=True, download=True, transform=tf)
    x0 = ds[args.index][0][None].to(device)       # one image -> (1,1,size,size), in [-1,1]

    # --- noise levels to test (timestep indices) ---
    T = cfg.timesteps
    levels = [int(T * f) for f in (0.2, 0.5, 0.8)]

    fig, axes = plt.subplots(len(levels), 4, figsize=(9, 2.5 * len(levels)))
    titles = ['original', 'noised', 'one-step\ndenoise', 'iterative\ndenoise']

    for row, t in enumerate(levels):
        # manually noise the image to exactly level t
        abar = diffusion.alpha_hat[t]
        eps = torch.randn_like(x0)
        x_t = torch.sqrt(abar) * x0 + torch.sqrt(1 - abar) * eps

        x_one = one_step_denoise(diffusion, x_t, t)
        x_iter = iterative_denoise(diffusion, x_t, t)

        for col, im in enumerate([x0, x_t, x_one, x_iter]):
            ax = axes[row, col]
            ax.imshow(disp(im), cmap='gray')
            ax.set_xticks([]); ax.set_yticks([])
            if row == 0:
                ax.set_title(titles[col], fontsize=11)
            if col == 0:
                ax.set_ylabel(f't = {t}/{T}', fontsize=10)

    plt.suptitle('DDPM denoising a specific image', y=1.0)
    plt.tight_layout()
    plt.savefig('test_denoise.png', dpi=130, bbox_inches='tight')
    print('wrote test_denoise.png')

if __name__ == '__main__':
    main2()