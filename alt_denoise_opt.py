import numpy as np
import torch


model = Unet(dim=64, dim_mults=(1,2,4,8), flash_attn=True, channels=1)
diffusion = GaussianDiffusion(model, image_size=128, timesteps=1000, sampling_timesteps=250)
diffusion.load_state_dict(torch.load('diffusion_prior.pt'))
diffusion.eval().cuda()

@torch.no_grad()
def denoise(x, t):                     # x: (B,1,128,128) in model's normalized range
    t = torch.full((x.shape[0],), t, device=x.device, dtype=torch.long)
    return diffusion.model_predictions(x, t).pred_x_start


def optimize(y, C, denoise, lam, rho, iterations):
    x = C.conj().T(y)                      # starting guess (assume C unitary)
    for i in range(iterations):
        grad  = C.conj().T(C(x) - y)       # grad of (1/2)||y - Cx||^2
        x_pre = x - rho * grad             # gradient (data-fidelity) step
        x     = denoise(x_pre, strength=sqrt(rho * lam))   # prox ≈ denoise
    return x

