"""
ast_diagnose.py {robust|why|seed}

Follow-up to ast_score.py. Pooled over F555W 22.5-24, at equal catalogue size.
  robust  does ours-rival depend on the detection statistic or match rule?
  why     what happens to the test stars each method misses
  seed    how much of our flux scatter is the solver's own random seed. The four
          test runs used seeds 0-3 on the same real sky, so real sources far from
          any test star are repeat measurements that differ only by seed.
"""
import os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, uniform_filter
from scipy.spatial import cKDTree
import json
from pathlib import Path
import ast_score as A
from rl_rival import D
S = (1, 2, 3, 4); M = ("ours", "rival"); BASE = str(A.R/"cmd_bands_full_joint_sc")
RUNS = [""]+[f"_s{q}" for q in os.environ.get("OURS_SEEDS", "").split(",") if q]   # OURS_SEEDS=10,11,12 averages those reruns too
T = {s: dict(np.load(D/f"m32_ast/ast{s}_stars.npz")) for s in S}

def tiles(m, seed, b):
    meta = json.loads((D/f"m32_fullj_sc_{b}/meta.json").read_text()); C = np.array(meta["corners"]); a = meta["normalization"]["scale_a"]
    if m == "ours": im = np.mean([np.load(Path(f"{BASE}{'_ast' if seed else ''}{seed}{x}")/b/"val_recon.npy") for x in RUNS], 0).reshape(-1, 128, 128)/a
    else: f = np.load(f"rl_out/{'ast'+str(seed) if seed else 'rl'}_{b}.npy").astype(float); im = np.stack([f[i:i+128, j:j+128] for i, j in C])
    return (im-np.array([A.sky_stats(t)[0] for t in im])[:, None, None])*1., C, a, meta["photometry"]

def cat(job):
    """Catalogue with the detection image smoothed by a Gaussian of `w` px (0 = local maxima, as scored)."""
    m, seed, w, sig = job; out = {}; I = {b: tiles(m, seed, b) for b in A.BANDS}; im, C, _, _ = I["f555w"]
    det = gaussian_filter(im, (0, w, w)) if w else im
    e = np.zeros((128, 128), bool); e[4:-4, 4:-4] = True; pk = np.nonzero((det >= maximum_filter(det, (0, 3, 3))) & (det > 0) & e); c = C[pk[0]]
    for b in A.BANDS:
        x, _, a, P = I[b]; f = (9*uniform_filter(x, (0, 3, 3)))[pk]; out["s"+b] = f*a/sig[b][pk[0]]; out["m"+b] = -2.5*np.log10(np.clip(f, 1e-9, None)/P["exptime"])+P["stmag_zp"]
    return dict(p=np.c_[c[:, 1]+pk[2], c[:, 0]+pk[1]].astype(float), v=out["mf555w"], b=out["mf435w"], sv=out["sf555w"], sb=out["sf435w"])

def zero(cats, m):
    e = []
    for s in S:
        c, t = cats[m, s], T[s]; q = np.flatnonzero(c["sv"] > 10); g = t["v"] < 22; d, j = cKDTree(c["p"][q]).query(np.c_[t["x"], t["y"]][g]); e.append((c["v"][q[j]]-t["v"][g])[d <= 1])
    return np.median(np.concatenate(e))

RANK = {"V-only": lambda c: c["sv"], "both-band": lambda c: np.minimum(c["sv"], c["sb"])}
def hits(cats, m, rk, n, zp, rad=1., dm=1.):
    r0 = rk(cats[m, ""]); th = np.sort(r0)[-n]; h, f = [], []
    def go(c, k, t):
        q = np.flatnonzero(k); d, j = cKDTree(c["p"][q]).query(np.c_[t["x"], t["y"]]); return (d <= rad) & (abs(c["v"][q[j]]-zp-t["v"]) < dm)
    for s in S: h.append(go(cats[m, s], rk(cats[m, s]) >= th, T[s])); f.append(go(cats[m, ""], r0 >= th, T[s]))
    return np.concatenate(h), np.concatenate(f), th

if __name__ == "__main__":
    mode = sys.argv[1]; sig = A.noise(); v = np.concatenate([T[s]["v"] for s in S]); P = (v >= 22.5) & (v < 24)
    if mode == "robust":
        for w in (0, .7):
            with ProcessPoolExecutor(3) as ex: jobs = [(m, s, w, sig) for m in M for s in ("",)+S]; cats = dict(zip([j[:2] for j in jobs], ex.map(cat, jobs)))
            zp = {m: zero(cats, m) for m in M}
            for name, rk in RANK.items():
                for cut in (10, 7, 5):
                    n = int((rk(cats["rival", ""]) >= cut).sum())
                    for rad, dm in ((1, 1), (1.5, 1), (1, 9)):
                        o = {m: hits(cats, m, rk, n, zp[m], rad, dm) for m in M}; c = {m: (o[m][0][P].mean()-o[m][1][P].mean())/(1-o[m][1][P].mean()) for m in M}; d = (o["ours"][0]*1.-o["rival"][0])[P]; se = d.std()/P.sum()**.5
                        print(f"detect {'gauss 0.7' if w else 'peak     '} {name:9s} N={n:5d} match {rad}px/{dm}mag: ours {c['ours']:.3f} rival {c['rival']:.3f}  diff {c['ours']-c['rival']:+.3f}+-{se:.3f} ({(c['ours']-c['rival'])/se:+.1f} sigma)", flush=True)
    if mode == "why":
        with ProcessPoolExecutor(3) as ex: jobs = [(m, s, 0, sig) for m in M for s in ("",)+S]; cats = dict(zip([j[:2] for j in jobs], ex.map(cat, jobs)))
        for name, rk in RANK.items():
            n = int((rk(cats["rival", ""]) >= 7).sum())
            for m in M:
                zp = zero(cats, m); th = np.sort(rk(cats[m, ""]))[-n]; lab = []; off = []; dv = []; r = rk(cats[m, ""]) >= th
                for s in S:
                    c, t = cats[m, s], T[s]; xy = np.c_[t["x"], t["y"]]; k = rk(c) >= th; tr = cKDTree(c["p"])
                    for i, idx in enumerate(tr.query_ball_point(xy, 1.0)):
                        idx = np.array(idx, int); ok = idx[k[idx]] if len(idx) else idx; g = abs(c["v"][ok]-zp-t["v"][i]) < 1 if len(ok) else np.array([])
                        lab.append(0 if g.any() else 1 if len(ok) else 2 if len(idx) else 3)
                        j = ok[np.argmin(abs(c["v"][ok]-zp-t["v"][i]))] if g.any() else -1; dv.append(c["v"][j]-zp-t["v"][i] if j >= 0 else np.nan)
                lab, dv = np.array(lab), np.array(dv); print(f"{name} N={n} {m}: recovered {np.mean(lab[P]==0):.3f} | above cut but >1 mag off {np.mean(lab[P]==1):.3f} | peak there, below cut {np.mean(lab[P]==2):.3f} | no peak within 1 px {np.mean(lab[P]==3):.3f}")
                print("    F555W mag error (median, scatter) of recovered: " + "  ".join(f"{lo:.1f}: {np.nanmedian(dv[q]):+.3f}+-{A.mad(dv[q & np.isfinite(dv)]):.3f}" for lo in np.arange(21, 24, .5) for q in [(v >= lo) & (v < lo+.5)]))
    if mode == "seed":
        for m in M:
            c = cat((m, "", 0, sig)); F = {}
            allp = np.concatenate([np.c_[T[s]["x"], T[s]["y"]] for s in S]); far = cKDTree(allp).query(c["p"])[0] > 12
            for b in A.BANDS:
                fl = []
                for s in ("",)+S:
                    im, C, a, ph = tiles(m, s, b); g = 9*uniform_filter(im, (0, 3, 3)); key = {tuple(x): i for i, x in enumerate(C)}
                    ti = getattr(tiles, "_", None); fl.append(g)
                F[b] = np.stack(fl); C0 = C
            # positions -> tile index: corners tile the frame, use the tile whose interior holds the peak
            ti = np.full(len(c["p"]), -1); x, y = c["p"].T
            for i, (r0, c0) in enumerate(C0): ti[(y >= r0+4) & (y < r0+124) & (x >= c0+4) & (x < c0+124)] = i
            ok = far & (ti >= 0) & (c["sv"] > 5); yy, xx = (y-C0[ti, 0]).astype(int), (x-C0[ti, 1]).astype(int); V = c["v"]-(-.219 if m == "ours" else -.121)
            G = {b: F[b][:, ti[ok], yy[ok], xx[ok]] for b in A.BANDS}
            print(f"\n{m}: {ok.sum()} real sources >12 px from every test star; magnitude scatter between runs\n  F555W    n | seed 0 vs clean (same seed) | seeds 1-3 vs each other: F555W  F435W  colour")
            mg = {b: -2.5*np.log10(np.clip(G[b], 1e-6, None)) for b in A.BANDS}
            for lo in np.arange(21, 24.5, .5):
                q = (V[ok] >= lo) & (V[ok] < lo+.5)
                if q.sum() < 10: continue
                pr = lambda z: np.mean([A.mad(z[i][q]-z[j][q]) for i, j in ((2, 3), (2, 4), (3, 4))])/2**.5
                print(f"  {lo:.1f} {q.sum():6d} | {A.mad((mg['f555w'][1]-mg['f555w'][0])[q]):.4f} | {pr(mg['f555w']):.3f}  {pr(mg['f435w']):.3f}  {pr(mg['f435w']-mg['f555w']):.3f}")
