"""
starlist_make.py

Builds m32_starlist.npy, the (F435W, F555W) catalogue magnitudes that
starfield.py draws from, plus the number of stars per pixel.

Fainter than F555W 20.9 it is the simulation's own star list (stars.dat),
shifted so that its clump lands where the real one is. Brighter than that the
real catalogue is complete, so its measured magnitudes are used directly (counts
and colours only; no pixels of the rival image are ever used for training).
"""
import numpy as np
from rl_rival import D
CAT = "/home/alex/noir_ml/results/cmd_fullframe/analysis/cmd_out_ff_joint_sc/cmd_catalogues.npz"
SHIFT = (-4.30, -4.06)      # F435W, F555W: clump at 21.84 / 21.12, midway between our and the rival's catalogue
JOIN = 20.9
s = np.loadtxt(D/"m32_sim/stars.dat", skiprows=1)[:, 2:4]+SHIFT; c = np.load(CAT)
v = c["rival_m555"]; b = v+np.clip(c["rival_colour"], -.8, 1.8); keep = v < JOIN; faint = s[s[:, 1] >= JOIN]
out = np.concatenate([np.stack([b, v], 1)[keep], faint]).astype(np.float32); np.save("m32_starlist.npy", out)
print(f"{keep.sum()} real bright + {len(faint)} faint = {len(out)} stars ({(s[:, 1] < JOIN).sum()} simulated bright ones replaced); counts per 0.5 mag from F555W 18:", np.histogram(out[:, 1], np.arange(18, 24.1, .5))[0])
