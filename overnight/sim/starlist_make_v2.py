"""starlist_make_v2.py   (proposed replacement of starlist_make.py)
Builds new/m32_starlist_v2.npy, the (F435W, F555W) list that starfield.py draws from; its length is the number of stars per 2048x2048 px.

Input: density_v2.npz, numbers of stars per 0.1 mag of F555W and 0.1 mag of colour, found by unfold.py. Where each part comes from:
  F555W < 23.95   fitted: the numbers AND colours that make simulated sky + the rival's method reproduce the counts, magnitudes and
                  colours of the rival-method catalogue on HALF of the real frame. So this part rests on the rival's method (catalogue only,
                  never its pixels), corrected for its blending, incompleteness and noise.
  F555W > 23.95   not measurable: shape and colours of the simulation's stars.dat (as in the old list), scaled to join on.
Usage: starlist_make_v2.py          list from density_v2.npz
       starlist_make_v2.py average  first rebuild density_v2.npz as the mean of the last unfold iterations"""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; GV, GC = np.arange(17, 28.01, .1), np.arange(-1.2, 2.61, .1)
if sys.argv[1:] == ["average"]:
    G = [np.histogram2d(L[:, 1], L[:, 0]-L[:, 1], bins=(GV, GC))[0] for L in (np.load(HERE/f"cache/list_u{k}.npy") for k in (3, 4, 5))]; z = np.load(HERE/"unfold_state.npz")
    np.savez(HERE/"density_v2.npz", H=np.mean(G+[z["H"]], 0), faint=z["faint"], iterations=z["k"])
H = np.load(HERE/"density_v2.npz")["H"]; r = np.random.default_rng(20261226); n = np.floor(H+r.random(H.shape)).astype(int); i, j = np.nonzero(n); k = n[i, j]; i, j = np.repeat(i, k), np.repeat(j, k)
v = GV[i]+.1*r.random(len(i)); L = np.c_[v+GC[j]+.1*r.random(len(i)), v].astype(np.float32); np.save(HERE/"new/m32_starlist_v2.npy", L)
if __name__ == "__main__":
    old = np.load(HERE.parents[1]/"m32_starlist.npy"); e = np.arange(18, 28.1, .5); print(f"{len(L)} stars (old list {len(old)})\nF555W     old     new   ratio   colour 16/50/84%: old | new")
    for a in e[:-1]:
        p, q = (x[(x[:, 1] >= a) & (x[:, 1] < a+.5)] for x in (old, L)); c = lambda x: np.percentile(x[:, 0]-x[:, 1], (16, 50, 84)).round(2) if len(x) else ""
        print(f"{a:.1f}  {len(p):7d} {len(q):7d}  {len(q)/max(len(p),1):5.2f}   {c(p)} | {c(q)}")
