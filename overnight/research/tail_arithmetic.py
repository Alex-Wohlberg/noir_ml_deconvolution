"""Pure arithmetic on the production schedule (rho 0.1 x 1.05^k, lam 0.01, 450 iterations, 4 steps, t 1..188). No network."""
import sys; from pathlib import Path; import numpy as np; sys.path.insert(0, str(Path.home()/"noir_ml/mycode")); from train_conditional_diffusion import cosine_alpha_bar
import torch; ab = cosine_alpha_bar(1000, dtype=torch.float64).numpy(); s = np.sqrt((1-ab)/ab); rho = .1*1.05**np.arange(450); t = np.array([max(1, min(188, int(abs(s-(.01/r)**.5).argmin()))) for r in rho])
calls = np.array([len(np.unique(np.linspace(0, q, 4).astype(int))) for q in t]); k = int((t == 1).argmax())
print("network calls per run, per tile, per filter:", calls.sum(), "| first iteration that starts at t = 1:", k, "| calls after it:", calls[k:].sum(), "| calls before it:", calls[:k].sum())
print("weight of the data (at most 1) against rho: at that iteration 1 :", round(rho[k], 1), "| at the end 1 :", f"{rho[-1]:.1e}", "| summed pull 1/(1+rho) over all later iterations:", round((1/(1+rho[k:])).sum(), 3), "| over the earlier ones:", round((1/(1+rho[:k])).sum(), 1))
print("noise added at t = 1:", round(s[1], 5), "network units =", round(1.0857*10.376988*s[1], 3), "mag on a bright star pixel, or", round(150*10.376988*s[1], 1), "flux units on an empty one")
