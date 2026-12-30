"""Where does the light of the bright F555W stars that cross dims go? Growth of light with box size, centred on the star; tile totals include the sky."""
import numpy as np, ast_score as A, ast_diagnose as G, xb_score as X
from scipy.ndimage import maximum_filter
I = {}
for m in ("cross", "solo", "old", "rival"):
    if m != "rival": G.BASE, G.RUNS = str(A.R/X.ARMS[m]), [""]
    I[m], C, a, P = G.tiles("rival" if m == "rival" else "ours", "", "f555w")
r = I["rival"]; e = np.zeros((128, 128), bool); e[14:-14, 14:-14] = True; pk = np.array(np.nonzero((r >= maximum_filter(r, (0, 9, 9))) & e)).T
S = lambda m, h: np.array([I[m][t, y-h:y+h+1, x-h:x+h+1].sum() for t, y, x in pk]); R = {h: S("rival", h) for h in (1, 4, 7, 10, 13)}; Q = {m: {h: S(m, h) for h in R} for m in ("cross", "solo", "old")}
mag = -2.5*np.log10(np.clip(R[4], 1, None)/P["exptime"])+P["stmag_zp"]+.121; b = mag < 19.5; bad = b & (Q["cross"][4]/R[4] < .7); print(f"{b.sum()} stars brighter than 19.5, {bad.sum()} dimmed by cross")
for n, g in (("dimmed", bad), ("other bright", b & ~bad)):
    for m in Q: print(f"  {n:12s} {m:5s} median light within box / rival: "+"  ".join(f"{2*h+1}px {np.median(Q[m][h][g]/R[h][g]):.2f}" for h in R))
