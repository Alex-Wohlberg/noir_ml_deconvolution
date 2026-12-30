"""
gain_conflict.py

Do the prior and the data term agree on how much light a star has?

The simulation was rendered as observed = g*(PSF * ideal) + sky with g about 0.87
(F435W) and 0.83 (F555W), so the prior learned to draw stars 1/g too bright for a
data term with gain 1.0, which is what the real-frame runs use.
For each solve this refits g and sky from the reconstruction itself:
  g = 1     the reconstruction obeys the data term it was given
  g ~ 0.85  the prior overruled it
Reported tile by tile (median), with the misfit before and after refitting.
"""
import json
import numpy as np, torch
from scipy.signal import fftconvolve
from red_pnp_deconvolve import TorchNorm, load_kernel
from ast_score import R
from cmd_two_band import PSF
from rl_rival import D
for b in ("f435w", "f555w"):
    d = D/f"m32_fullj_sc_{b}"; o = TorchNorm(json.loads((d/"norm.json").read_text())["observed"]).inverse(torch.from_numpy(np.load(d/"val_observed.npy")).double()).numpy()[:, 0]
    p = np.asarray(load_kernel(PSF[b]), float); p /= p.sum(); x = np.mean([np.load(R/f"cmd_bands_full_joint_sc{q}"/b/"val_recon.npy") for q in ("", "_s10", "_s11", "_s12")], 0).reshape(-1, 128, 128)
    out = []; s = slice(16, -16)
    for t in range(0, 256):
        m = fftconvolve(x[t], p, mode="same")[s, s].ravel(); y = o[t][s, s].ravel(); A = np.c_[m, np.ones_like(m)]
        g = np.linalg.lstsq(A, y, rcond=None)[0]; k = np.median(y-m); out.append((g[0], g[1], k, (y-m-k).std(), (y-A@g).std()))
    q = np.array(out); print(f"{b}: refitted gain median {np.median(q[:,0]):.3f} (16-84%: {np.percentile(q[:,0],16):.3f}-{np.percentile(q[:,0],84):.3f});  misfit rms with gain 1: {np.median(q[:,3]):.1f}, refitted: {np.median(q[:,4]):.1f};  sky with gain 1 {np.median(q[:,2]):.1f}, refitted {np.median(q[:,1]):.1f}")
