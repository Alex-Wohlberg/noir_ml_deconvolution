"""
scale_bug_paired.py

Is the scaling effect consistent tile by tile, and what does it do to COLOUR?

Pairs each arm with its control on the same 8 tiles and prints per-tile matched
and extra counts, then the B-V zero-point shift of matched sources: for each
reference star found in both bands of an arm pair, colour error = recovered
colour minus reference colour (truth for sim, the rival for real).

Usage: python scale_bug_paired.py
"""
import json
import numpy as np
from scipy.spatial import cKDTree
from scale_bug_arms import OUT, STD, unit, inv, peaks
K = 100
def load(arm):
    d = OUT/arm; a = json.loads((d/"arm.json").read_text()); n = json.loads((d/"norm.json").read_text()); s = a["scale"]
    t = np.load(d/"val_ideal.npy").astype(float); t = (t if a["real"] else inv(n["ideal"], t))[:, 0]/s
    r = np.load(OUT/f"{arm}_rec/val_recon.npy").reshape(t.shape).astype(float)/s
    return t, r, np.sqrt(K/(unit(a["psf"])**2).sum())*STD[a["band"]]
def cat(im, c): return peaks(im - np.median(im), c)
def tiles(arm):
    t, r, c = load(arm); m, x = [], []
    for u, v in zip(t, r):
        pt, _ = cat(u, c); pd, _ = cat(v, c); h = (cKDTree(pd).query(pt)[0] <= 1.0001).sum(); m.append(int(h)); x.append(len(pd)-int(h))
    return np.array(m), np.array(x)
for a, b in (("V0", "V2"), ("B0", "B2"), ("RV1", "RV0"), ("RB1", "RB0")):
    (m0, x0), (m1, x1) = tiles(a), tiles(b); d = m1-m0
    print(f"{b} (wrong scale) minus {a} (right scale): matched per tile {d.tolist()} sum {d.sum()} t={d.mean()/(d.std(ddof=1)/8**.5):.1f}; extra {(x1-x0).tolist()} sum {(x1-x0).sum()}")
def colour(B, V):
    (tb, rb, cb), (tv, rv, cv) = load(B), load(V); E, M = [], []
    for i in range(8):
        P = [cat(x[i], .5*c) for x, c in ((tv, cv), (tb, cb), (rv, cv), (rb, cb))]
        p, f = P[0]; J = [cKDTree(q[0]).query(p) for q in P[1:]]; ok = np.all([j[0] <= 1.0001 for j in J], 0) & (f > cv)
        g = [q[1][j[1][ok]] for q, j in zip(P[1:], J)]; E += list(-2.5*np.log10((g[2]/g[1])/(g[0]/f[ok])))
        M += list(f[ok]/cv)
    E, M = np.array(E), np.array(M)
    return " ".join(f"{l}: {np.median(E[s]):+.3f} (nMAD {1.4826*np.median(abs(E[s]-np.median(E[s]))):.3f}, n {s.sum()})" for l, s in (("bright >5x cut", M > 5), ("1-5x cut", M <= 5)))
print("B-V error, mag:")
for n, b, v in (("sim, right scale", "B0", "V0"), ("sim, wrong scale", "B2", "V2"), ("real, corrected", "RB1", "RV1"), ("real, as run", "RB0", "RV0")): print(f"  {n:17s} {colour(b, v)}")
