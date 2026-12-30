"""
blend_limit.py       how much signal does each star keep once its neighbours' light AND positions are unknown too?

For star j the noiseless scene (j plus its neighbours) is refitted WITHOUT j: every neighbour's light in both filters, its
position and a flat sky are free (Gauss-Newton with damping). What is left over,
    snr_eff(j)^2 = min over models without j of  sum over filters of |scene - model|^2 / noise variance,
is the expected drop in chi^2 when j is added. No method, network or fit, can tell "j is there" from "its neighbours are a bit
brighter and elsewhere" with less evidence than this, unless its PRIOR knowledge of stars decides it.
Two versions: neighbours = the brighter stars only (generous: faint ones cost nothing), or all stars brighter than F555W 24.6.
Field: paper_benchmark/cache/field.npz (simulated M32, every star known), upper half. Output blend_limit.npz.
"""
import sys; sys.dont_write_bytecode = True; from pathlib import Path; H = Path(__file__).resolve().parent; MY = H.parents[2]; sys.path[:0] = [str(MY)]
import os; os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np; from scipy.ndimage import spline_filter, map_coordinates; from scipy.spatial import cKDTree; from concurrent.futures import ProcessPoolExecutor
import importlib.util; _s = importlib.util.spec_from_file_location("sfr", MY/"overnight/retrain/starfield.py"); S = importlib.util.module_from_spec(_s); _s.loader.exec_module(S)
F = np.load(MY/"paper_benchmark/cache/field.npz"); x, y, v, b = (F[k].astype(float) for k in "xyvb"); fl = np.stack([S.SCALE[i]*S.EXPT*10**(-.4*(m-S.ZP[i])) for i, m in ((0, b), (1, v))], 1); R, RN = 9, 7.
def psf(i):
    p = np.nan_to_num(S.fits.getdata(MY/S.PSFS[i]).astype(float)).squeeze(); p = np.pad(p/p.sum(), 8)
    if i == 1: k = np.hypot(np.fft.fftfreq(47)[:, None], np.fft.fftfreq(47)[None]); p = np.fft.ifft2(np.fft.fft2(p)*(k < S.VCUT)).real                 # the F555W noise and signal both stop at this frequency
    return spline_filter(p, 3)
P = [psf(0), psf(1)]; g = np.arange(-R, R+1.); GY, GX = np.meshgrid(g, g, indexing="ij")
def tmpl(i, dx, dy):  # star at offset dx, dy from the stamp centre -> stamps (n, px)
    return map_coordinates(P[i], [GY[None]-dy[:, None, None]+23, GX[None]-dx[:, None, None]+23], order=3, prefilter=False).reshape(len(dx), GX.size)
sky = [F["obs"][i] for i in (0, 1)]; TREE = cKDTree(np.c_[x, y])
def one(j, mode):
    q = np.array([k for k in TREE.query_ball_point([x[j], y[j]], RN) if k != j and v[k] < (v[j] if mode == "brighter" else 24.6)], int); cx, cy = np.rint(x[j]), np.rint(y[j]); ox, oy = x[q]-cx, y[q]-cy; ix, iy = int(cx), int(cy); w = []
    for i in (0, 1): o = np.maximum(sky[i][iy-R:iy+R+1, ix-R:ix+R+1]-S.SKY[i], 0).ravel(); w.append(1/np.sqrt(S.NOISE[i]+S.NSLOPE[i]*o))
    tj = [tmpl(i, np.array([x[j]-cx]), np.array([y[j]-cy]))[0] for i in (0, 1)]; scene = [fl[j, i]*tj[i]+(fl[q, i]@tmpl(i, ox, oy) if len(q) else 0) for i in (0, 1)]; iso = sum(((fl[j, i]*tj[i]*w[i])**2).sum() for i in (0, 1))
    n = len(q); px, py = ox.copy(), oy.copy(); lam, best = 1e-3, np.inf; one_ = np.ones(GX.size)
    def solve(px, py):  # light and sky by linear least squares; returns residual and light
        r, A = [], []
        for i in (0, 1): M = np.vstack([tmpl(i, px, py), one_])*w[i]; a, *_ = np.linalg.lstsq(M.T, scene[i]*w[i], rcond=1e-9); r.append(scene[i]*w[i]-a@M); A.append(a[:n])
        return r, A
    r, A = solve(px, py); c = sum((q_**2).sum() for q_ in r); c1 = c
    for _ in range(25 if n else 0):
        e = .05; J, rr = [], []
        for i in (0, 1):
            M = np.vstack([tmpl(i, px, py), one_])*w[i]; D = np.vstack([A[i][:, None]*(tmpl(i, px+e, py)-tmpl(i, px-e, py))/(2*e), A[i][:, None]*(tmpl(i, px, py+e)-tmpl(i, px, py-e))/(2*e)])*w[i]
            Q, _ = np.linalg.qr(M.T); J.append(D-(D@Q)@Q.T); rr.append(r[i])
        J, rr = np.hstack(J), np.hstack(rr); N = J@J.T; gr = J@rr; ok = False
        for _ in range(6):
            s = np.linalg.solve(N+lam*np.diag(np.diag(N)+1e-6), gr); s = np.clip(s, -.5, .5); r2, A2 = solve(px+s[:n], py+s[n:]); c2 = sum((q_**2).sum() for q_ in r2)
            if c2 < c: ok = True; break
            lam *= 5
        if not ok: break
        done = c-c2 < 1e-3*c; px, py, r, A, c, lam = px+s[:n], py+s[n:], r2, A2, c2, lam/5
        if done: break
    return j, iso**.5, c1**.5, c**.5, n
def part(a): idx, mode = a; return [one(j, mode) for j in idx]
if __name__ == "__main__":
    k = np.flatnonzero((v > 20) & (v < 24.7) & (x > 20) & (x < 1003) & (y > 20) & (y < 512)); out = {}
    if "try" in sys.argv: import time; t = time.time(); [print([round(float(u), 2) for u in one(j, m)]) for j in k[:6] for m in ("brighter", "all")]; t = time.time(); part((k[:60], "brighter")); print((time.time()-t)/60, "s per star,", len(k), "stars"); sys.exit()
    with ProcessPoolExecutor(3) as ex:
        for m in ("brighter", "all"): r = np.array([z for o in ex.map(part, [(c, m) for c in np.array_split(k, 60)]) for z in o]); out[m] = r[:, 1:]
    np.savez(H/"blend_limit.npz", j=k, **out); print("done", len(k))
