"""How precisely can two networks be compared? Old planted frames 1-4, old saved images (cross four runs, solo one run); nothing new is scored.
Same finder for all: 0.7 px smoothing, sub-pixel centre, 3x3 light. Lists of 30471 (7 sigma) and 48585 (5 sigma). Error from 256 px sky cells and from stars."""
import sys, os; H = "/home/alex/noir_ml/mycode"; sys.path[:0] = [H+"/overnight/review", H]; os.chdir(H)
import numpy as np, json, itertools
import smallnets_check as K; K.N = 2048
from scipy.spatial import cKDTree
from rl_rival import D
R = "/home/alex/noir_ml/results/cmd_fullframe/"; CO = json.loads((D/"m32_fullj_sc_f555w/meta.json").read_text())["corners"]; T = {s: dict(np.load(D/f"m32_ast/ast{s}_stars.npz")) for s in (1, 2, 3, 4)}
def whole(p):
    t = np.load(p).reshape(-1, 128, 128).astype(float); o = np.zeros((2048, 2048))
    for q, (i, j) in zip(t, CO): o[i:i+128, j:j+128] = q-np.median(q)
    return o
RUN = ("", "_s10", "_s11", "_s12"); IM = {(r, s): whole(R+f"cmd_xb_cross{'_ast'+str(s) if s else ''}{r}/f555w/val_recon.npy") for r in RUN for s in range(5)}; IM.update({("solo", s): whole(R+f"cmd_xb_solo{'_ast'+str(s) if s else ''}/f555w/val_recon.npy") for s in range(5)}); IM.update({("rival", s): (lambda f: whole2(f))(np.load(f"rl_out/{'ast'+str(s) if s else 'rl'}_f555w.npy").astype(float)) for s in range(5)} if False else {})
def lst(keys): out = {}; [out.__setitem__(s, K.pk(np.mean([IM[k, s] for k in keys], 0), .7)) for s in range(5)]; return out
v = np.concatenate([T[s]["v"] for s in T]); xy = np.concatenate([np.c_[T[s]["x"], T[s]["y"]] for s in T]); fr = np.concatenate([[s]*len(T[s]["v"]) for s in T]); cell = (xy[:, 0]//256*8+xy[:, 1]//256).astype(int); P = (v >= 22.5) & (v < 24)
def go(c, n, rad=1.5):
    th = np.sort(c[0]["f"])[-n]; q = {s: (c[s]["p"][c[s]["f"] >= th], -2.5*np.log10(c[s]["f"][c[s]["f"] >= th])) for s in c}; z = np.median(np.concatenate([(q[s][1][j]-T[s]["v"])[(d < 1) & (T[s]["v"] < 22)] for s in T for d, j in [cKDTree(q[s][0]).query(np.c_[T[s]["x"], T[s]["y"]])]])); o = []; e = []
    for s in T:
        r = []
        for k in (s, 0): d, j = cKDTree(q[k][0]).query(np.c_[T[s]["x"], T[s]["y"]]); w = (d < rad) & (abs(q[k][1][j]-z-T[s]["v"]) < 1); r.append(w*1.); e.append(np.where(w, q[k][1][j]-z-T[s]["v"], np.nan)) if k else 0
        o.append(r[0]-r[1])
    return np.concatenate(o), np.concatenate(e)
def D_(a, b, g):
    x = 100*(a-b); c = np.unique(cell); w = np.array([[x[g & (cell == k)].sum(), (g & (cell == k)).sum()] for k in c]); m = w[:, 0].sum()/w[:, 1].sum(); return m, ((w[:, 0]-m*w[:, 1])**2).sum()**.5/w[:, 1].sum(), x[g].std()/g.sum()**.5
C = {"avg4": lst(RUN), "solo": lst(["solo"])}; C.update({r or "s0": lst([r]) for r in RUN}); C.update({"a": lst(RUN[:2]), "b": lst(RUN[2:]), "c": lst([RUN[0], RUN[2]]), "d": lst([RUN[1], RUN[3]])})
for n in (30471, 48585):
    o = {k: go(c, n) for k, c in C.items()}; print(f"list {n}, stars 22.5-24: {P.sum()}  (difference, error from sky cells, error from stars)")
    for a, b, t in (("s0", "_s10", "one run - one run"), ("_s11", "_s12", "one run - one run"), ("a", "b", "2-run - other 2-run"), ("c", "d", "2-run - other 2-run"), ("avg4", "s0", "4 runs - one of them"), ("s0", "solo", "different networks, one run each"), ("avg4", "solo", "4 runs - other network, one run")): print(f"  {t:36s} %+.1f  %.2f  %.2f"%D_(o[a][0], o[b][0], P), " by frame", [round(D_(o[a][0], o[b][0], P & (fr == s))[0], 1) for s in T])
    e = o["avg4"][1]; print("  avg4 median F555W error:", "  ".join(f"{lo}: {np.nanmedian(e[g]):+.3f}+-{1.25*1.4826*np.nanmedian(abs(e[g]-np.nanmedian(e[g])))/np.isfinite(e[g]).sum()**.5:.3f}" for lo in np.arange(21, 24, .5) for g in [(v >= lo) & (v < lo+.5)]))
