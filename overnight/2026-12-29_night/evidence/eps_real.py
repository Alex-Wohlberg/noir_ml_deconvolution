"""eps_real.py EPS[c]...: truth-free choice of eps (c: with the PSF correction of realscore.PSFMOD). On an eighth of the REAL clean frame: added stars around bright stars against the simulated field (where the PSF is exact)."""
import sys, time, numpy as np, realscore as R, evidence as V; from scipy.spatial import cKDTree; from multiprocessing import get_context
net = R.netmap(0)*np.array(R.SC)[:, None, None]; obs = R.observed(0); o = V.OPT; cells = [c for c in V.grid(2048, 2048, o) if 700 <= c[0] < 956]; area = len(cells)*576/1024**2
def pool(parts):
    with get_context("fork").Pool(2) as p: return p.map(V._part, parts, chunksize=1)
for e in sys.argv[1:]:
    t = time.time(); c = V.catalogue(obs, net, dict(T_add=3., T_keep=3., eps=float(e.strip("c")), psf=R.PSFMOD if "c" in e else None), cells=cells, pool=pool); np.savez(R.W/f"eps_{e}.npz", **c); a = c["added"]; sn = c["f"][:, 1]/881; p = np.c_[c["x"], c["y"]]; k = a & (sn > 2); out = []
    for lo, hi in ((20, 60), (60, 200), (200, 1e9)):
        b = ~a & (sn >= lo) & (sn < hi); d, _ = cKDTree(p[b]).query(p[k]); r = np.array((0, 2, 3, 4, 6, 9)); n = np.histogram(d, r)[0]; out.append(f"S/N {lo}+ ({b.sum()}) "+" ".join(f"{1000*q/b.sum()/np.pi/(w*w-u*u):.1f}" for u, w, q in zip(r[:-1], r[1:], n)))
    print(f"eps {e}: {time.time()-t:.0f} s, added per field {a.sum()/area:.0f}, E>4 {(k & (c['E'] > 4)).sum()/area:.0f}; per star and px^2 x1000 at r 0-2, 2-3, 3-4, 4-6, 6-9: "+" | ".join(out), flush=True)
