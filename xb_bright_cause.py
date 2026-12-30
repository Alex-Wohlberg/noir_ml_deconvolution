"""What makes cross smear bright F555W stars? Same network, right vs wrong other-filter tile (wrong = rolled by 37 tiles), and how the smearing goes with brightness and colour."""
import numpy as np, ast_score as A, ast_diagnose as G, xb_score as X
from scipy.ndimage import maximum_filter
I = {}
for k, m, runs in (("cross", "cross", [""]), ("avg4", "cross", ["", "_s10", "_s11", "_s12"]), ("wrong", "wrong", [""]), ("solo", "solo", [""])): G.BASE, G.RUNS = str(A.R/X.ARMS[m]), runs; I[k], C, a, P = G.tiles("ours", "", "f555w")
r, _, _, _ = G.tiles("rival", "", "f555w"); rb, _, _, PB = G.tiles("rival", "", "f435w"); I["rival"] = r; e = np.zeros((128, 128), bool); e[5:-5, 5:-5] = True
pk = np.array(np.nonzero((r >= maximum_filter(r, (0, 9, 9))) & e)).T; S = lambda im: np.array([im[t, y-4:y+5, x-4:x+5].sum() for t, y, x in pk]); R = S(r); mag = -2.5*np.log10(np.clip(R, 1, None)/P["exptime"])+P["stmag_zp"]+.121
col = -2.5*np.log10(np.clip(S(rb), 1, None)/PB["exptime"])+PB["stmag_zp"]+.078-mag; q = {m: S(I[m])/R for m in I}
for lo, hi in ((0, 19), (19, 19.5), (19.5, 20), (20, 20.5)): g = (mag >= lo) & (mag < hi); print(f"F555W {lo}-{hi}: {g.sum()} stars, below 70% of the rival's light: "+"  ".join(f"{m} {(q[m][g] < .7).sum()}" for m in ("cross", "avg4", "wrong", "solo")))
b = (mag < 19.5) & (q["cross"] < .7); print("dimmed in cross: mag", mag[b].round(1), "colour", col[b].round(2), "\n  cross", q["cross"][b].round(2), "\n  wrong", q["wrong"][b].round(2), "\n  solo ", q["solo"][b].round(2)); o = (mag < 19.5) & ~b; print("median colour dimmed / not:", np.median(col[b]).round(2), np.median(col[o]).round(2))
w = (mag < 19.5) & (q["wrong"] < .7); print("dimmed in wrong, also in cross:", (w & b).sum(), "of", w.sum())
