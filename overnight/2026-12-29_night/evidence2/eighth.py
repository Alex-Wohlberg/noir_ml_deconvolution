"""eighth.py LABEL=PSF:EPS:REG ...: truth-free tests of a PSF on an eighth of the clean frame. LABEL=@file.npz scores a saved whole frame instead; `sim` is the reference."""
import sys, time, numpy as np, realscore as R, evidence as V; from scipy.spatial import cKDTree; from multiprocessing import get_context
W2 = R.Path(V.__file__).resolve().parent; TH = 3.14
def pool(parts):
    with get_context("fork").Pool(2) as p: return p.map(V._part, parts, chunksize=1)
def report(nm, c, area):
    e = (np.minimum(c["x"] % 128, 127-c["x"] % 128) > 3.5) & (np.minimum(c["y"] % 128, 127-c["y"] % 128) > 3.5); c = {k: v[e] for k, v in c.items()}; area *= (120/128)**2     # the scorer leaves these strips out
    a = c["added"]; sn = c["f"][:, 1]/881; p = np.c_[c["x"], c["y"]]; L = a & (.7*sn > TH); med = np.median((-2.5*np.log10(np.maximum(c["net"][:, 0], 1)/np.maximum(c["net"][:, 1], 1)))[~a & (c["net"][:, 1] > 5*881)]); col = -2.5*np.log10(np.maximum(c["f"][:, 0], 1e-3)/np.maximum(c["f"][:, 1], 1e-3))-med; wild = abs(col) > 1
    s0 = c["net"][:, 1]/881; B = p[~a & (s0 > 20)]; d, j = cKDTree(B).query(p[L]); v = (p[L]-B[j])[d < 3]; w = wild[L][d < 3]; n = len(v); sh = lambda q: f"{(q > 0).mean():.3f}+-{.5/max(len(q), 1)**.5:.3f}"; den = []
    for lo, hi in ((20, 60), (60, 200), (200, 1e9)): b = ~a & (s0 >= lo) & (s0 < hi); d, _ = cKDTree(p[b]).query(p[L]); den.append(f"{1000*(d < 2).sum()/b.sum()/np.pi/4:.1f}/{1000*((d >= 2) & (d < 3)).sum()/b.sum()/np.pi/5:.1f}")
    print(f"{nm:14s} per 1024 field: listed {L.sum()/area:.0f}, wild colour {100*wild[L].mean():.1f}%, no F435W light {100*(c['f'][L, 0] <= 0).mean():.1f}% | E 3-3.5, 3.5-4, 4-5, 5-7, 7+: "+" ".join(f"{(L & (c['E'] >= l) & (c['E'] < h)).sum()/area:.0f}" for l, h in ((3, 3.5), (3.5, 4), (4, 5), (5, 7), (7, 99)))+f" | near S/N>20: n {n}, +x {sh(v[:, 0])}, +y {sh(v[:, 1])}, +x of wild ones {sh(v[w, 0])} (n {w.sum()}) | density x1000 at r 0-2/2-3 of S/N 20-60, 60-200, 200+: "+"  ".join(den), flush=True)
if __name__ == "__main__":
    net = R.netmap(0)*np.array(R.SC)[:, None, None]; obs = R.observed(0); cells = [c for c in V.grid(2048, 2048, V.OPT) if 700 <= c[0] < 956]
    for q in sys.argv[1:]:
        l, z = q.split("=")
        if z[0] == "@":
            c = dict(np.load(z[1:]))
            if "real" in z and "whole" not in l: k = (c["start"][:, 1] >= 695.5) & (c["start"][:, 1] < 959.5); k = np.where(c["added"], (c["y"] >= 695.5) & (c["y"] < 959.5), k); c = {a: b[k] for a, b in c.items()}; report(l, c, len(cells)*576/1024**2)
            else: report(l, c, 4 if "real" in z else 1)
        else: psf, eps, reg = z.split(":"); c = V.catalogue(obs, net, dict(T_add=3., T_keep=3., eps=float(eps), psf=psf or None, reg=reg or None), cells=cells, pool=pool); np.savez(W2/f"work/eighth_{l}.npz", **c); report(l, c, len(cells)*576/1024**2)
