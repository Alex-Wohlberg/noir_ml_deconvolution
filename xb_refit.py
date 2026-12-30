"""
xb_refit.py {fit METHOD SEED|score}       METHOD: cross, solo, old, rival;  SEED: 0 = clean frame

Take star POSITIONS from each method's image, but measure every BRIGHTNESS by
fitting all stars at once to the OBSERVED frame (PSF fitting; stars
that come out negative are dropped). Same recipe for every method, so only the positions differ. Tests
whether our depth is lost in the star list or in noisy brightnesses.
EXPLORATORY: designed after seeing xb_score.py's results.
"""
import json, os, sys
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.ndimage import maximum_filter, uniform_filter
from scipy.linalg import cho_factor, cho_solve
from astropy.io import fits
import ast_score as A, ast_diagnose as G, xb_score as X
from cmd_two_band import PSF
from red_pnp_deconvolve import load_kernel
from rl_rival import D, FILES, rd
C = Path(os.environ["XB_CACHE"]); H = 12; Q = 8
def stamps(b):
    p = np.asarray(load_kernel(PSF[b]), float); p /= p.sum(); q = np.zeros((64, 64)); h, w = p.shape; r = min(h//2, H); c = h//2; q[32-r:32+r+1, 32-r:32+r+1] = p[c-r:c+r+1, w//2-r:w//2+r+1]
    F = np.fft.fft2(q); u, v = np.fft.fftfreq(64)[:, None], np.fft.fftfreq(64)[None]; g = np.arange(-Q//2, Q//2+1)/Q
    return np.array([[np.fft.ifft2(F*np.exp(-2j*np.pi*(u*y+v*x))).real[32-H:33+H, 32-H:33+H] for x in g] for y in g])
def fit(m, s):
    sig = A.noise(); G.BASE, G.RUNS = str(A.R/X.ARMS[m]) if m != "rival" else "", [""]; kind = "rival" if m == "rival" else "ours"; sd = s if s else ""
    full = np.zeros((2048, 2048)); snr = np.zeros((2048, 2048)); im, cor, a, _ = G.tiles(kind, sd, "f555w")
    for t, (i, j), z in zip(im, cor, sig["f555w"]): full[i:i+128, j:j+128] = t; snr[i:i+128, j:j+128] = 9*uniform_filter(t, 3)*a/z
    y, x = np.nonzero((full >= maximum_filter(full, 3)) & (full > 0) & (snr > 3)); w = np.pad(np.clip(full, 0, None), 1); n = np.stack([[w[y+1+dy, x+1+dx] for dx in (-1, 0, 1)] for dy in (-1, 0, 1)]); tot = n.sum((0, 1))
    fy, fx = y+np.clip((n[2].sum(0)-n[0].sum(0))/tot, -.5, .5), x+np.clip((n[:, 2].sum(0)-n[:, 0].sum(0))/tot, -.5, .5); out = dict(p=np.c_[x, y].astype(float))
    key = {tuple(c): i for i, c in enumerate(cor)}; yy, xx = np.mgrid[-H:H+1, -H:H+1]
    for b in A.BANDS:
        obs = rd(FILES[b][0]) if not s else fits.getdata(D/f"m32_ast/ast{s}_{b}.fits").astype(float); S = stamps(b); P = json.loads((D/f"m32_fullj_sc_{b}/meta.json").read_text())["photometry"]; F, E = np.zeros(len(x)), np.full(len(x), np.inf)
        k0 = .745 if b == "f435w" else .9224; v0 = (1000 if b == "f435w" else 1500)/k0**2; med = np.median(obs); W = 1/np.sqrt(np.clip(v0+3.75*(uniform_filter(obs, 3)-med), .4*v0, None))
        for r in range(0, int(os.environ.get('ROWS', 2048)), 128):
            for c in range(0, 2048, 128):
                r0, r1, c0, c1 = max(r-12, 0), min(r+140, 2048), max(c-12, 0), min(c+140, 2048); q = np.flatnonzero((y >= r0-6) & (y < r1+6) & (x >= c0-6) & (x < c1+6)); n = len(q); wd = c1-c0
                iy, ix = np.round(fy[q]).astype(int), np.round(fx[q]).astype(int); ky, kx = [np.round((f-i)*Q).astype(int)+Q//2 for f, i in ((fy[q], iy), (fx[q], ix))]
                R, K = iy[:, None, None]+yy-r0, ix[:, None, None]+xx-c0; ok = (R >= 0) & (R < r1-r0) & (K >= 0) & (K < wd); col = np.broadcast_to(np.arange(n)[:, None, None], ok.shape)
                w1 = W[r0:r1, c0:c1].ravel(); row = (R*wd+K)[ok]; M = sp.csc_matrix((S[ky, kx][ok]*w1[row], (row, col[ok])), shape=(len(w1), n)); d = obs[r0:r1, c0:c1].ravel()*w1
                N = np.empty((n+1, n+1)); N[:n, :n] = (M.T@M).toarray(); N[n, :n] = N[:n, n] = M.T@w1; N[n, n] = w1@w1; rhs = np.r_[M.T@d, w1@d]; g = np.sqrt(np.diag(N)); g[g == 0] = 1
                N = N/g/g[:, None]; N[np.diag_indices(n+1)] += 1e-6; t = rhs/g; act = np.arange(n+1)
                for _ in range(40):          # drop stars that come out negative until none do
                    f = cho_solve(cho_factor(N[np.ix_(act, act)]), t[act]); bad = f <= 0
                    if not bad.any(): break
                    act = act[~(bad & (f <= np.quantile(f[bad], .5)))]
                e = np.full(n+1, np.inf); e[act] = np.sqrt(np.diag(np.linalg.inv(N[np.ix_(act, act)]))); u = np.zeros(n+1); u[act] = np.clip(f, 0, None); f = u
                own = (y[q] >= r) & (y[q] < r+128) & (x[q] >= c) & (x[q] < c+128); F[q[own]] = (f/g)[:n][own]; E[q[own]] = (e/g)[:n][own]
        out[b] = F; out["e"+b] = E; out["m"+b] = -2.5*np.log10(np.clip(F, 1e-9, None)/P["exptime"])+P["stmag_zp"]
    np.savez(C/f"refit_{m}_{s}.npz", **out); print(m, s, len(x), flush=True)
def cat(m, s):
    z = np.load(C/f"refit_{m}_{s if s else 0}.npz"); p = z["p"]; k = np.all((p % 128 >= 4) & (p % 128 < 124), 1); return dict(p=p[k], v=z["mf555w"][k], b=z["mf435w"][k], sv=(z["f555w"]/z["ef555w"])[k], sb=(z["f435w"]/z["ef435w"])[k])
if __name__ == "__main__":
    if sys.argv[1] == "fit": fit(sys.argv[2], int(sys.argv[3])); sys.exit()
    raw = X.load(0); v = np.concatenate([G.T[s]["v"] for s in G.S]); P = (v >= 22.5) & (v < 24); ms = [m for m in ("cross", "solo", "old", "rival") if (C/f"refit_{m}_4.npz").exists()]
    cats = {("fit "+m, s): cat(m, s) for m in ms for s in ("",)+G.S}; cats.update({(m, s): raw[m, s] for m in ("cross", "rival") for s in ("",)+G.S}); M = ["cross", "rival"]+["fit "+m for m in ms]; zp = {m: X.zeros(cats, m) for m in M}; print({m: {k: round(float(q), 3) for k, q in z.items()} for m, z in zp.items()})
    for name, rk in G.RANK.items():
        for cut in (10, 7, 5):
            n = int((rk(raw["rival", ""]) >= cut).sum()); o = {m: X.run(cats, m, rk, n, zp[m], G.S) for m in M}; print(f"\n{name} N={n}, 22.5-24")
            ok = np.all([np.isfinite(o[m][3]) for m in M], 0)
            for m in M: x, e = X.diff(o[m], o["rival"], P); x2, e2 = X.diff(o[m], o["fit rival"], P); print(f"  {m:10s} {X.comp(o[m], P):.3f}  vs rival as published {x:+.3f}+-{e:.3f}  vs refit rival {x2:+.3f}+-{e2:.3f}  limit {X.half(o[m], v):.2f}  21-22.5 {X.comp(o[m], v < 22.5):.3f}  colour scatter 22/22.5/23: "+"/".join(f"{A.mad(o[m][3][g]):.3f}" for lo in (22, 22.5, 23) for g in [ok & (v >= lo) & (v < lo+.5)]))
