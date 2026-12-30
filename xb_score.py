"""
xb_score.py {score|robust 0|robust 0.7|colour}   (set XB_CACHE to a folder for the saved catalogues)

Scores the two-band retrain (cmd_xb_cross / solo / wrong) with the previous
joint model and the rival, on the same artificial stars in the REAL frames.
Same detection, matching and equal-catalogue-size rule as ast_score.py; every
difference is paired star by star. `wrong` exists for test frame 1 only, so its
comparison uses frame 1 for every method.
"""
import os, pickle, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import ast_score as A, ast_diagnose as G
ARMS = {"cross": "cmd_xb_cross", "solo": "cmd_xb_solo", "old": "cmd_bands_full_joint_sc", "wrong": "cmd_xb_wrong", "rival": None}
SS = lambda m: (1,) if m == "wrong" else G.S
def job(x):
    arm, s, w, sig = x
    if arm != "rival": G.BASE, G.RUNS = str(A.R/ARMS[arm]), [""]
    return G.cat(("rival" if arm == "rival" else "ours", s, w, sig))
def load(w=0, arms=ARMS):
    f = Path(os.environ.get("XB_CACHE", "/tmp"))/f"xb_cats_{w}.pkl"   # the catalogues take 2 min; reuse them
    if f.exists(): return pickle.loads(f.read_bytes())
    sig = A.noise(); J = [(m, s, w, sig) for m in arms for s in ("",)+SS(m)]
    with ProcessPoolExecutor(int(os.environ.get("NP", 3))) as ex: cats = dict(zip([j[:2] for j in J], ex.map(job, J)))
    f.write_bytes(pickle.dumps(cats)); return cats
def find(c, k, t, zp, rad=1., dm=1.):
    q = np.flatnonzero(k); d, j = cKDTree(c["p"][q]).query(np.c_[t["x"], t["y"]]); j = q[j]; return np.where((d <= rad) & (abs(c["v"][j]-zp-t["v"]) < dm), j, -1)
def zeros(cats, m):
    e = {"v": [], "b": []}
    for s in SS(m):
        c, t = cats[m, s], G.T[s]; q = np.flatnonzero(c["sv"] > 10); g = t["v"] < 22; d, j = cKDTree(c["p"][q]).query(np.c_[t["x"], t["y"]][g])
        for x in e: e[x].append((c[x][q[j]]-t[x][g])[d <= 1])
    return {x: np.median(np.concatenate(e[x])) for x in e}
def run(cats, m, rk, n, zp, seeds, rad=1., dm=1.):
    """hit, floor, extra sources near the star, colour error, F555W error; one row per test star."""
    r0 = rk(cats[m, ""]); th = np.sort(r0)[-n]; o = [[] for _ in range(5)]
    for s in seeds:
        c, t = cats[m, s], G.T[s]; k = rk(c) >= th; j = find(c, k, t, zp["v"], rad, dm); f = find(cats[m, ""], r0 >= th, t, zp["v"], rad, dm) >= 0; xy = np.c_[t["x"], t["y"]]; h = j >= 0
        cnt = lambda cc, kk: cKDTree(cc["p"][kk]).query_ball_point(xy, 6, return_length=True); ok = h & (c["sb"][j] > 0)
        for a, b in zip(o, (h, f, cnt(c, k)-cnt(cats[m, ""], r0 >= th)-h, np.where(ok, c["b"][j]-c["v"][j]-zp["b"]+zp["v"]-t["b"]+t["v"], np.nan), np.where(h, c["v"][j]-zp["v"]-t["v"], np.nan))): a.append(b)
    return [np.concatenate(x) for x in o]
comp = lambda o, P: (o[0][P].mean()-o[1][P].mean())/(1-o[1][P].mean())
def diff(a, b, P):   # paired, floors included star by star
    d = ((a[0]*1.-a[1])-(b[0]*1.-b[1]))[P]; return comp(a, P)-comp(b, P), d.std()/P.sum()**.5
def half(o, v):
    c = [comp(o, (v >= lo) & (v < lo+.5)) for lo in A.BINS]; k = next((i for i in range(1, len(c)) if c[i] < .5 <= c[i-1]), None); return A.BINS[k-1]+.25+.5*(c[k-1]-.5)/(c[k-1]-c[k]) if k else np.nan
if __name__ == "__main__":
    mode = sys.argv[1]; V = lambda S: np.concatenate([G.T[s]["v"] for s in S]); four = ["cross", "solo", "old", "rival"]
    for w in ((float(sys.argv[2]) if float(sys.argv[2]) else 0,) if mode == "robust" else (0,)):
        cats = load(w); zp = {m: zeros(cats, m) for m in ARMS}
        if w == 0: print("zero points", {m: {k: round(float(z), 3) for k, z in q.items()} for m, q in zp.items()})
        for name, rk in [(k, G.RANK[k]) for k in os.environ.get("LISTS", "V-only,both-band").split(",")]:
            for cut in (10, 7, 5):
                n = int((rk(cats["rival", ""]) >= cut).sum())
                if mode == "robust":
                    for rad, dm in ((1, 1), (1.5, 1), (1, .5), (1, 9)):
                        v = V(G.S); P = (v >= 22.5) & (v < 24); o = {m: run(cats, m, rk, n, zp[m], G.S, rad, dm) for m in four}; print(f"smooth {w} {name:9s} N={n:5d} {rad}px/{dm}mag "+"  ".join(f"{a}-{b} {x:+.3f}+-{e:.3f} ({x/e:+.1f}s)" for a, b in (("cross", "rival"), ("solo", "rival"), ("cross", "solo"), ("solo", "old")) for x, e in [diff(o[a], o[b], P)]), flush=True)
                    continue
                print(f"\n=== {name}, {n} sources on the clean frame (rival at {cut} sigma)")
                for S, ms, pairs in ((G.S, four, (("cross", "rival"), ("solo", "rival"), ("old", "rival"), ("cross", "solo"), ("solo", "old"))), ((1,), list(ARMS), (("cross", "wrong"), ("wrong", "solo"), ("wrong", "rival"), ("cross", "rival")))):
                    v = V(S); true = np.concatenate([G.T[s]["b"]-G.T[s]["v"] for s in S]); o = {m: run(cats, m, rk, n, zp[m], S) for m in ms}
                    if mode == "colour":
                        if len(S) == 1: continue
                        ok = np.all([np.isfinite(o[m][3]) for m in ms], 0)
                        for lo in np.arange(21, 24, .5):
                            g = ok & (v >= lo) & (v < lo+.5)
                            if g.sum() > 20: print(f"  {lo:.1f} n{g.sum():5d}  colour bias+-scatter: "+"  ".join(f"{m} {np.median(o[m][3][g]):+.3f}+-{A.mad(o[m][3][g]):.3f}" for m in ms)+"   F555W: "+"  ".join(f"{m} {np.median(o[m][4][g]):+.3f}+-{A.mad(o[m][4][g]):.3f}" for m in ms))
                        for a, b in ((21, 22.5), (22.5, 24)):
                            g = ok & (v >= a) & (v < b); q = np.percentile(true[g], [0, 20, 80, 100]); r = np.random.default_rng(0); idx = np.flatnonzero(g)
                            def sl(m, i): return np.polyfit(true[i], np.clip(o[m][3][i], -1, 1), 1)[0]
                            print(f"  F555W {a}-{b} n{g.sum()} true colour 20/80%: {q[1]:.2f}/{q[2]:.2f}; error slope per mag of true colour: "+"  ".join(f"{m} {sl(m, idx):+.3f}+-{np.std([sl(m, r.choice(idx, len(idx))) for _ in range(200)]):.3f}" for m in ms))
                            for nm, u in (("bluest 20%", true <= q[1]), ("reddest 20%", true >= q[2])): print(f"     {nm}: "+"  ".join(f"{m} {np.median(o[m][3][g & u]):+.3f}+-{A.mad(o[m][3][g & u]):.3f}" for m in ms))
                        continue
                    print(f" test frames {S}")
                    for lab, P in (("21-22.5", v < 22.5), ("22.5-24", (v >= 22.5) & (v < 24))): print(f"  {lab}: "+"  ".join(f"{m} {comp(o[m], P):.3f} (extra {o[m][2][P].mean():+.2f})" for m in ms)+"\n     "+"  ".join(f"{a}-{b} {x:+.3f}+-{e:.3f}" for a, b in pairs for x, e in [diff(o[a], o[b], P)]))
                    print("  50% limit: "+"  ".join(f"{m} {half(o[m], v):.2f}" for m in ms)+"\n  frame by frame cross-rival / solo-rival, 22.5-24: "+"  ".join(f"{diff(run(cats, 'cross', rk, n, zp['cross'], (s,)), run(cats, 'rival', rk, n, zp['rival'], (s,)), (G.T[s]['v'] >= 22.5) & (G.T[s]['v'] < 24))[0]:+.3f}/{diff(run(cats, 'solo', rk, n, zp['solo'], (s,)), run(cats, 'rival', rk, n, zp['rival'], (s,)), (G.T[s]['v'] >= 22.5) & (G.T[s]['v'] < 24))[0]:+.3f}" for s in S))
