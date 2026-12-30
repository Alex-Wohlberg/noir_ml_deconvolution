"""
ast_forced.py [ours_seeds]

Brightness measured at the KNOWN position of every test star, found or not, so
nothing is hidden by selection. Error = (flux in the star's 3x3 box on the test
frame, minus the same box on the clean frame) vs. (total flux in the box), in
units of the isolated-star noise. Separates three causes of a missed star:
  bias     the method does not put the star's light at its position
  scatter  the light is there but uncertain
  crowd    what was already in the box (neighbours, sky residue) before the star
"""
import os, sys
os.environ["OURS_SEEDS"] = sys.argv[1] if len(sys.argv) > 1 else ""
import numpy as np
import ast_score as A, ast_diagnose as G
from scipy.ndimage import uniform_filter
sig = A.noise(); mad = A.mad
for b in A.BANDS:
    key = b[1:] ; mk = "v" if b == "f555w" else "b"
    print(f"\n{b}: input S/N if isolated | per method: recovered light/input (median, scatter), crowd scatter in sigma, share of stars with S/N > 5 at their own position")
    res = {}
    for m in G.M:
        c0, C, a, P = G.tiles(m, "", b); u0 = 9*uniform_filter(c0, (0, 3, 3)); S0 = np.array([A.sky_stats(t)[1] for t in c0]); rows = []
        for s in G.S:
            u1 = 9*uniform_filter(G.tiles(m, s, b)[0], (0, 3, 3)); t = G.T[s]
            f = P["exptime"]*10**(-.4*(t[mk]-P["stmag_zp"]))
            for x, y, F, V in zip(t["x"], t["y"], f, t["v"]):
                i = np.flatnonzero((C[:, 0]+4 <= y) & (y < C[:, 0]+124) & (C[:, 1]+4 <= x) & (x < C[:, 1]+124))
                if not len(i): continue
                i = i[0]; yy, xx = int(round(y-C[i, 0])), int(round(x-C[i, 1])); n = sig[b][i]/a
                rows.append((V, F/n, (u1[i, yy, xx]-u0[i, yy, xx])/F, u0[i, yy, xx]/n, u1[i, yy, xx]/n))
        res[m] = np.array(rows)
    for lo in np.arange(21, 25, .5):
        r = f"  V {lo:.1f}-{lo+.5:.1f}"
        for m in G.M:
            q = res[m]; q = q[(q[:, 0] >= lo) & (q[:, 0] < lo+.5)]
            r += (f"  S/N {np.median(q[:,1]):5.1f}" if m == "ours" else "")+f" | {m}: {np.median(q[:,2]):.2f}+-{mad(q[:,2]):.2f}, noise {mad(q[:,2])*np.median(q[:,1]):4.1f}, crowd {np.percentile(q[:,3],84):5.1f}, found {np.mean(q[:,4]>5):.2f}"
        print(r)
