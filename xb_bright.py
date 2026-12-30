"""Do the retrained models keep the light of the brightest F555W stars? Flux in a 9x9 px box / rival's, clean frame + 4 test frames."""
import json, numpy as np, ast_score as A, ast_diagnose as G, xb_score as X
from concurrent.futures import ProcessPoolExecutor
from scipy.ndimage import maximum_filter, uniform_filter
def box(j):
    m, s, b = j
    if m != "rival": G.BASE, G.RUNS = str(A.R/X.ARMS[m]), [""]
    im, C, a, P = G.tiles("rival" if m == "rival" else "ours", s, b); return 81*uniform_filter(im, (0, 9, 9)), P, C, im if (m, s, b) == ("rival", "", "f555w") else None
if __name__ == "__main__":
    J = [(m, s, b) for b in A.BANDS for m in ("cross", "solo", "old", "rival") for s in ("", 1, 2, 3, 4)]
    with ProcessPoolExecutor(4) as ex: R = dict(zip(J, ex.map(box, J)))
    f, P, C, im = R["rival", "", "f555w"]; e = np.zeros((128, 128), bool); e[8:-8, 8:-8] = True; pk = np.nonzero((f >= maximum_filter(f, (0, 9, 9))) & e); mag = -2.5*np.log10(np.clip(f[pk], 1, None)/P["exptime"])+P["stmag_zp"]+.121
    for lo, hi in ((0, 18.5), (18.5, 19), (19, 19.5), (19.5, 20), (20, 20.5)):
        q = (mag >= lo) & (mag < hi); i = tuple(p[q] for p in pk); print(f"\nF555W {lo}-{hi}: {q.sum()} stars")
        for b in A.BANDS:
            r = R["rival", "", b][0][i]
            for m in ("cross", "solo", "old"): x = np.array([R[m, s, b][0][i]/R["rival", s, b][0][i] for s in ("", 1, 2, 3, 4)]); print(f"  {b} {m:5s} light/rival median {np.median(x[0]):.2f}, worst {x[0].min():.2f}; below 0.7 per frame: {(x < .7).sum(1)}, in all five: {(x < .7).all(0).sum()}")
