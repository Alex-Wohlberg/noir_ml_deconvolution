"""
xb_extra.py {why|seed ARM|ens NAME=ARM+ARM,...}      follow-ups to xb_score.py

  why    what happens to the faint test stars each method misses (22.5-24)
  seed   solver's own random scatter: real sources far from any test star, same sky, seeds 1-3
  ens    average the images of several arms, then score them like any other method
         (EXPLORATORY: chosen after seeing the scores)
"""
import json, os, pickle, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter
from scipy.spatial import cKDTree
import ast_score as A, ast_diagnose as G, xb_score as X
v = np.concatenate([G.T[s]["v"] for s in G.S]); P = (v >= 22.5) & (v < 24)
def ens_job(x):
    arms, s, sig = x; plain = G.tiles
    def tiles(m, seed, b):
        o = []
        for a in arms:
            if a == "rival": o.append(plain("rival", seed, b))
            else: G.BASE, G.RUNS = str(A.R/X.ARMS[a]), [""]; o.append(plain("ours", seed, b))
        return (np.mean([q[0] for q in o], 0),)+o[0][1:]
    G.tiles = tiles
    try: return G.cat(("ours", s, 0, sig))
    finally: G.tiles = plain
if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "seed":
        m = sys.argv[2]; G.BASE = str(A.R/X.ARMS[m]) if m != "rival" else ""; kind = "rival" if m == "rival" else "ours"; c = X.load(0)[m, ""]; allp = np.concatenate([np.c_[G.T[s]["x"], G.T[s]["y"]] for s in G.S]); far = cKDTree(allp).query(c["p"])[0] > 12; F = {}
        for b in A.BANDS:
            g = []
            for s in (2, 3, 4): im, C, _, _ = G.tiles(kind, s, b); g.append(9*uniform_filter(im, (0, 3, 3)))
            F[b] = np.stack(g)
        x, y = c["p"].T; ti = np.full(len(x), -1)
        for i, (r, q) in enumerate(C): ti[(y >= r+4) & (y < r+124) & (x >= q+4) & (x < q+124)] = i
        ok = far & (ti >= 0) & (c["sv"] > 5); yy, xx = (y-C[ti, 0]).astype(int)[ok], (x-C[ti, 1]).astype(int)[ok]; V = c["v"][ok]-(-.036 if m in ("cross", "solo") else -.219 if m == "old" else -.121)
        mg = {b: -2.5*np.log10(np.clip(F[b][:, ti[ok], yy, xx], 1e-6, None)) for b in A.BANDS}; pr = lambda z, q: np.mean([A.mad(z[i][q]-z[j][q]) for i, j in ((0, 1), (0, 2), (1, 2))])/2**.5
        print(f"{m}: run-to-run scatter F555W / F435W / colour: "+"  ".join(f"{lo:.1f}: {pr(mg['f555w'], q):.3f}/{pr(mg['f435w'], q):.3f}/{pr(mg['f435w']-mg['f555w'], q):.3f}" for lo in np.arange(21, 24, .5) for q in [(V >= lo) & (V < lo+.5)]))
    if mode == "why":
        cats = X.load(0)
        for name, rk in G.RANK.items():
            n = int((rk(cats["rival", ""]) >= 7).sum())
            for m in ("cross", "solo", "old", "rival"):
                zp = X.zeros(cats, m)["v"]; r0 = rk(cats[m, ""]); th = np.sort(r0)[-n]; lab = []; sb = []; sv = []
                for s in G.S:
                    c, t = cats[m, s], G.T[s]; k = rk(c) >= th; j = X.find(c, k, t, zp); d, i = cKDTree(c["p"]).query(np.c_[t["x"], t["y"]]); lab.append(np.where(j >= 0, 0, np.where(d > 1, 3, np.where(k[i], 1, 2)))); near = d <= 1; sb.append(np.where(near, c["sb"][i], np.nan)); sv.append(np.where(near, c["sv"][i], np.nan))
                lab, sb, sv = map(np.concatenate, (lab, sb, sv)); print(f"{name} N={n} {m:5s} cut {th:4.1f}: recovered {np.mean(lab[P]==0):.3f} | wrong brightness {np.mean(lab[P]==1):.3f} | peak there but too weak {np.mean(lab[P]==2):.3f} | no peak {np.mean(lab[P]==3):.3f} | median signal F555W {np.nanmedian(sv[P]):.1f} F435W {np.nanmedian(sb[P]):.1f}; F435W erased (<1 sigma) {np.nanmean((sb < 1)[P & np.isfinite(sb)]):.3f}")
    if mode == "ens":
        E = {k: q.split("+") for k, q in (z.split("=") for z in sys.argv[2].split(","))}; sig = A.noise(); J = [(m, s, sig) for m in E for s in ("",)+G.S]
        with ProcessPoolExecutor(int(os.environ.get("NP", 3))) as ex: new = dict(zip([j[:2] for j in J], ex.map(ens_job, [(E[m], s, g) for m, s, g in J])))
        cats = X.load(0); cats.update(new); zp = {m: X.zeros(cats, m) for m in ["cross", "rival"]+list(E)}
        for name, rk in G.RANK.items():
            for cut in (10, 7, 5):
                n = int((rk(cats["rival", ""]) >= cut).sum()); o = {m: X.run(cats, m, rk, n, zp[m], G.S) for m in zp}; ok = np.all([np.isfinite(q[3]) for q in o.values()], 0) & (v >= 22) & (v < 23)
                print(f"{name:9s} N={n:5d} 22.5-24: "+"  ".join(f"{m} {X.comp(o[m], P):.3f} ({X.diff(o[m], o['rival'], P)[0]:+.3f}+-{X.diff(o[m], o['rival'], P)[1]:.3f}) lim {X.half(o[m], v):.2f} col {A.mad(o[m][3][ok]):.3f}" for m in o))
