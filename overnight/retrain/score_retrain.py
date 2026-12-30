"""
score_retrain.py stage1 | stage2 | rehearse        FROZEN before the retrain (SHA in FROZEN.sha256). Rules: README.md.

New network (cmd_sky2_cross*) against the present one (cmd_xb_cross*) and the rival's method on planted frames 101-108.
Every method is treated the same: F555W mosaic, own sky removed tile by tile, 0.7 px smoothing to FIND peaks, light-weighted sub-pixel
centre, 3x3 brightness of the unsmoothed image, ranked by brightness over the observed noise. Lists have a fixed length on the clean
frame. A star is found if the nearest listed source is within 1.5 px and 1 mag; what the clean frame would have matched anyway is removed.
Errors: jackknife over 64 sky cells of 256 px (a cell holds the same real stars in all frames). Points = 100 x completeness.
 stage1    two runs per network (10, 11): can only reject
 stage2    four runs (first, 10, 11, 12): all rules
 rehearse  frames 1-4, networks already known: tests this script only
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter
from scipy.spatial import cKDTree
H = Path("/home/alex/noir_ml/mycode"); sys.path[:0] = [str(H), str(H/"overnight/arch_v2")]
import ast_score as A, lists as L
from rl_rival import D
B, V = "f435w", "f555w"; W = 2048; SM = .7; LISTS = {"F555W, 7 sigma": ("v", 30471), "F555W, 5 sigma": ("v", 48585), "both filters, 7 sigma": ("vb", 17527), "both filters, 5 sigma": ("vb", 26542)}
MT = {b: json.loads((D/f"m32_fullj_sc_{b}/meta.json").read_text()) for b in (B, V)}; CO = MT[V]["corners"]; NO = A.noise()
g = np.arange(W) % 128; g = (g < 4) | (g >= 124); EDGE = ~(g[:, None] | g[None]); TILE = {(i//128, j//128): k for k, (i, j) in enumerate(CO)}
def mosaic(arm, s, b):
    if arm == "rival": f = H/(f"rl_out/rl_{b}.npy" if not s else f"rl_out/ast{s}_{b}.npy" if s < 100 else f"overnight/planted/rl_ast{s}_{b}.npy"); f = np.load(f).astype(float); T = np.stack([f[i:i+128, j:j+128] for i, j in CO])
    else:
        base, runs = arm; T = 0
        for r in runs: q = np.load(A.R/f"{base}{'_ast'+str(s) if s else ''}{r}/{b}/val_recon.npy").reshape(-1, 128, 128); assert q.shape[0] == 256 and np.isfinite(q).all(), (arm, s, b, r); T = T+q.astype(float)/len(runs)
        T = T/MT[b]["normalization"]["scale_a"]
    o = np.zeros((W, W))
    for t, (i, j) in zip(T, CO): o[i:i+128, j:j+128] = t-A.sky_stats(t)[0]
    return o
def catalogue(arm, s):
    v, b = mosaic(arm, s, V), mosaic(arm, s, B); q = L.peaks(v, SM); i = np.rint(q["p"]).astype(int).clip(0, W-1); fb = (9*uniform_filter(b, 3))[i[:, 1], i[:, 0]]; k = EDGE[i[:, 1], i[:, 0]] & (q["f"] > 0); t = np.array([TILE[a, c] for a, c in zip(i[k, 1]//128, i[k, 0]//128)])
    mag = lambda f, x: -2.5*np.log10(np.clip(f, 1e-9, None)/MT[x]["photometry"]["exptime"])+MT[x]["photometry"]["stmag_zp"]; sn = lambda f, x: f*MT[x]["normalization"]["scale_a"]/NO[x][t]
    return dict(p=q["p"][k], v=mag(q["f"][k], V), b=mag(fb[k], B), sv=sn(q["f"][k], V), sb=sn(fb[k], B))
rank = lambda c, how: c["sv"] if how == "v" else np.minimum(c["sv"], c["sb"])
def find(c, k, t, zp):
    q = np.flatnonzero(k); d, j = cKDTree(c["p"][q]).query(np.c_[t["x"], t["y"]]); j = q[j]; return np.where((d <= 1.5) & (abs(c["v"][j]-zp-t["v"]) < 1), j, -1)
def zeros(cat, arm, S, T):
    e = {"v": [], "b": []}
    for s in S:
        c, t = cat[arm, s], T[s]; q = np.flatnonzero(c["sv"] > 10); m = (t["v"] > 20) & (t["v"] < 22); d, j = cKDTree(c["p"][q]).query(np.c_[t["x"], t["y"]][m])
        for x in e: e[x].append((c[x][q[j]]-t[x][m])[(d <= 1) & (c["sb"][q[j]] > 3)])
    return {x: float(np.median(np.concatenate(e[x]))) for x in e}
def score(cat, arm, S, T, zp, how, n):
    r0 = rank(cat[arm, 0], how); th = np.sort(r0)[-n]; h, f, dv, dc, ex = [], [], [], [], []
    for s in S:
        c, t = cat[arm, s], T[s]; k = rank(c, how) >= th; j = find(c, k, t, zp["v"]); ok = j >= 0; xy = np.c_[t["x"], t["y"]]; near = lambda c, k: cKDTree(c["p"][k]).query_ball_point(xy, 6, return_length=True)
        h.append(ok); f.append(find(cat[arm, 0], r0 >= th, t, zp["v"]) >= 0); dv.append(np.where(ok, c["v"][j]-zp["v"]-t["v"], np.nan)); dc.append(np.where(ok & (c["sb"][j] > 0), c["b"][j]-c["v"][j]-zp["b"]+zp["v"]-t["b"]+t["v"], np.nan)); ex.append(near(c, k)-near(cat[arm, 0], r0 >= th)-ok)
    return [np.concatenate(x).astype(float) for x in (h, f, dv, dc, ex)]
def jack(fn, cell):
    u = np.unique(cell); x = fn(np.ones(len(cell), bool)); j = np.array([fn(cell != c) for c in u]); return x, ((len(u)-1)/len(u)*((j-j.mean())**2).sum())**.5
comp = lambda o, m: 100*(o[0][m].mean()-o[1][m].mean())/(1-o[1][m].mean())
def main(mode):
    r4 = ("", "_s10", "_s11", "_s12"); X = "cmd_xb_cross"
    S, arms = {"stage1": (range(101, 109), dict(new=("cmd_sky2_cross", r4[1:3]), old=(X, r4[1:3]))), "stage2": (range(101, 109), dict(new=("cmd_sky2_cross", r4), old=(X, r4))),
               "rehearse": ((1, 2, 3, 4), dict(new=(X, r4[2:]), old=(X, r4[:2]), avg4=(X, r4), solo=("cmd_xb_solo", ("",))))}[mode]
    arms["rival"] = "rival"; T = {s: dict(np.load(D/f"m32_ast/ast{s}_stars.npz")) for s in S}; cat = {(a, s): catalogue(arms[a], s) for a in arms for s in (0, *S)}; zp = {a: zeros(cat, a, S, T) for a in arms}
    al = lambda k: np.concatenate([T[s][k] for s in S]); v, col, x, y, fr = al("v"), al("b")-al("v"), al("x"), al("y"), np.concatenate([np.full(len(T[s]["v"]), s) for s in S]); cell = (y//256).astype(int)*8+(x//256).astype(int); P = (v >= 22.5) & (v < 24)
    print(f"{mode}: {len(v)} planted stars, {P.sum()} at 22.5-24; zero points "+"  ".join(f"{a} {z['v']:+.3f}/{z['b']:+.3f}" for a, z in zp.items())); O, R = {}, {}
    pairs = [("new", "old"), ("new", "rival"), ("old", "rival")]+([("avg4", "rival"), ("avg4", "solo")] if mode == "rehearse" else []); dif = lambda a, b, m: jack(lambda q: comp(a, m & q)-comp(b, m & q), cell)
    for nm, (how, n) in LISTS.items():
        o = O[nm] = {a: score(cat, a, S, T, zp[a], how, n) for a in arms}; print(f"\n{nm}, {n} sources on the clean frame (stars 22.5-24)\n  complete: "+"  ".join(f"{a} {comp(o[a], P):.1f}" for a in arms)+"\n  extra sources within 6 px per star: "+"  ".join(f"{a} {o[a][4][P].mean():+.3f}" for a in arms))
        for a, b in pairs: R[nm, a, b] = dif(o[a], o[b], P); print(f"  {a:4s} - {b:5s} {R[nm, a, b][0]:+.1f} +- {R[nm, a, b][1]:.1f} | "+"  ".join(f"{lo}-{hi}: {z[0]:+.1f}+-{z[1]:.1f}" for lo, hi in ((22.5, 23), (23, 23.5), (23.5, 24), (24, 24.5)) for z in [dif(o[a], o[b], (v >= lo) & (v < hi))]))
    a0 = "F555W, 7 sigma"; o = O[a0]; print("\nnew - old frame by frame: "+"  ".join(f"{s} {comp(o['new'], P & (fr == s))-comp(o['old'], P & (fr == s)):+.1f}" for s in S))
    G = {n: dif(o["new"], o["old"], P & m) for n, m in (("bluer than 0.3", col < .3), ("redder", col >= .3))}; print("new - old by true colour: "+"  ".join(f"{n} {z[0]:+.1f}+-{z[1]:.1f}" for n, z in G.items()))
    e = {}; print("\nF555W error, median (scatter), both after a zero point from 20-22")
    for lo in np.arange(19, 24, .5):
        m = (v >= lo) & (v < lo+.5)
        if m.sum() > 20:
            for a in arms: q = o[a][2][m]; q = q[np.isfinite(q)]; e[a, lo] = np.median(q)
            print(f"  {lo}-{lo+.5} n{m.sum():5d}  "+"  ".join(f"{a} {e[a, lo]:+.3f} ({A.mad(o[a][2][m][np.isfinite(o[a][2][m])]):.3f})" for a in arms))
    print("colour error, stars found in both filters by every method (5 sigma list)"); o5 = O["both filters, 5 sigma"]; ok = np.all([np.isfinite(o5[a][3]) for a in arms], 0)
    for lo in (21, 22, 22.5, 23, 23.5):
        for n, c in (("blue", col < .3), ("red ", col >= .3)):
            m = ok & c & (v >= lo) & (v < lo+(1 if lo == 21 else .5))
            if m.sum() > 20: print(f"  from {lo} {n} n{m.sum():5d}  "+"  ".join(f"{a} {np.median(o5[a][3][m]):+.3f} ({A.mad(o5[a][3][m]):.3f})" for a in arms))
    c0 = cat["rival", 0]; m = c0["v"]-zp["rival"]["v"] < 19; print(f"known bright-star fault, clean frame: of {m.sum()} rival sources brighter than 19, 3x3 light more than 0.3 mag below the rival's: "+"  ".join(f"{a} {int((mg > .3).sum())}" for a in arms if a != "rival" for d, j in [cKDTree(cat[a, 0]["p"]).query(c0["p"][m], k=3, distance_upper_bound=2)] for mg in [np.where(np.isfinite(d), np.r_[cat[a, 0]["v"], np.inf][j]-zp[a]["v"], np.inf).min(1)-(c0["v"][m]-zp["rival"]["v"])]))
    z = R[a0, "new", "old"]; print("\nVERDICT"+(" (rehearsal, means nothing)" if mode == "rehearse" else "")); rej = z[0]+2*z[1] < 1
    if mode == "stage1": print("REJECT: the retrain does not bring 1 point" if rej else "NOT REJECTED: run stage 2. This is not a pass."); return
    L_ = [("new - old >= +1.0 and > 2 sigma", z[0] >= 1 and z[0] > 2*z[1]), ("new above the rival at 2 sigma", R[a0, "new", "rival"][0] > 2*R[a0, "new", "rival"][1])]+[(f"at most 1 point lost: {n}", R[n, "new", "old"][0] >= -1) for n in LISTS if n != a0]+[(f"at most 1 point lost: stars {n}", G[n][0] >= -1) for n in G]
    L_ += [(f"F555W error within 0.05 at {lo}", abs(e["new", lo]) <= .05) for lo in np.arange(19, 22.5, .5) if ("new", lo) in e]+[("F555W error at 22.5-23 at most 0.02 further from zero than old", abs(e["new", 22.5]) <= abs(e["old", 22.5])+.02)]
    for n, k in L_: print(f"  {'yes' if k else 'NO '}  {n}")
    print("PASS" if all(k for _, k in L_) else "REJECT" if rej else "UNDECIDED: train a second run")
if __name__ == "__main__": main(sys.argv[1])
