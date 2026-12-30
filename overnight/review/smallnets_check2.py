"""Reviewer's second check. A: wider/narrower PSF and rival+rank on simulated sky, one-to-one match (cached outputs only).
B: the simulator agent's saved source lists (sim/cache/abcat_*; no network is run): new - old sky recomputed with own code,
by frame, by planted colour, by half of the frame, with errors from 256 px cells; brightness errors. Nothing against avg4 is computed here."""
import sys, numpy as np
sys.path.insert(0, "/home/alex/noir_ml/mycode/overnight/review")
import smallnets_check as K, lists as L
from scipy.spatial import cKDTree
O, N = K.O, 1024
print("A. simulated sky, 1.5 px, 1 mag, one-to-one, 22.5-24")
for k in ("test", "wide", "narrow"):
    t = np.load(O+f"sim_{k}.npz"); tp, tf = t["p"], t["f"][:, 1]; m = K.mag(tf); keep = m < 26; r = K.bg(np.load(O+f"sim_rl_f555w_{k}.npy").astype(float)*K.SC/K.SD); c, _ = L.dedupe(L.claims(np.load(O+f"cache/cat_{k}_4000.npy"))); blk = (tp[:, 0]//128).clip(0, 7)*8+(tp[:, 1]//128).clip(0, 7); lab = (m >= 22.5) & (m < 24)
    for sig, sm, e in ((7, .7, 1), (5, 0, .5)):
        n = int((K.pk(r, 0)["f"] >= sig*.93).sum()); q0 = K.pk(r, sm); o = {}
        for nm, q in dict(rival=dict(q0, r=q0["f"]), rank=dict(q0, r=q0["f"]*L.nearby(c["mass"], q0["p"])**e), cat=dict(p=c["p"], f=np.sinh(c["av"]), r=L.score_of(c, 4.))).items():
            i = np.argsort(-q["r"])[:n]; q = dict(p=q["p"][i], f=q["f"][i]); d, j = cKDTree(q["p"]).query(tp); g = (tf > 25) & (d < 1.5); q["f"] = q["f"]/np.median(q["f"][j[g]]/tf[g]); H, F = np.zeros(len(tp)), np.zeros(len(tp))
            H[keep] = K.one2one(q, tp[keep], tf[keep], 1.5, 1.)[0]; F[keep] = np.mean([K.one2one(q, (tp[keep]+s) % N, tf[keep], 1.5, 1.)[0] for s in ([7, 5], [-9, 4])], 0); o[nm] = H, F
        a, b = K.diff(o, "cat", "rival", lab, blk), K.diff(o, "rank", "rival", lab, blk); print(f"  {k:6s} {sig} sigma list {n}: cat-rival {a[0]:+.1f}+-{a[1]:.1f}   rival+rank-rival {b[0]:+.1f}+-{b[1]:.1f}", flush=True)
print("\nB. real frame, planted stars, saved lists")
S = "/home/alex/noir_ml/mycode/overnight/sim/cache/"; R = np.load(S+"real_cats.npz"); SG = 881/.9224; T = {s: R[f"t{s}"] for s in range(1, 5)}
cats = {("rival", s): R[f"v{s or ''}"] for s in range(5)}
for a, st in (("old1", 6000), ("new1", 6000), ("old2", 2500), ("new2", 2500)):
    for s in range(5): cats[a, s] = np.load(S+f"abcat_{a}_{st}_{s}.npy")
v = np.concatenate([T[s][:, 2] for s in T]); col = np.concatenate([T[s][:, 3]-T[s][:, 2] for s in T]); fr = np.concatenate([[s]*len(T[s]) for s in T]); xy = np.concatenate([T[s][:, :2] for s in T]); half = ((xy[:, 0]//512+xy[:, 1]//512) % 2).astype(int); cell = (xy[:, 0]//256*8+xy[:, 1]//256).astype(int)
def go(m, n, rad):
    th = np.sort(cats[m, 0][:, 2])[-n]; mg = lambda q: -2.5*np.log10(q[:, 2]); cl = cats[m, 0][cats[m, 0][:, 2] >= th]; Q = {s: cats[m, s][cats[m, s][:, 2] >= th] for s in T}
    z = np.median(np.concatenate([(mg(Q[s])[j]-T[s][:, 2])[(d < 1) & (T[s][:, 2] < 22)] for s in T for d, j in [cKDTree(Q[s][:, :2]).query(T[s][:, :2])]])); h, f, e = [], [], []
    for s in T:                                      # any entry within rad and 1 mag, one entry cannot serve two planted stars (they are far apart)
        for q, o in ((Q[s], h), (cl, f)):
            d, j = cKDTree(q[:, :2]).query(T[s][:, :2], k=4, distance_upper_bound=rad); ok = np.isfinite(d); dm = mg(q)[np.where(ok, j, 0)]-z-T[s][:, 2:3]; w = ok & (abs(dm) < 1); o.append(w.any(1))
            if o is h: e.append(np.where(w.any(1), dm[np.arange(len(dm)), w.argmax(1)], np.nan))
    return np.concatenate(h)*1., np.concatenate(f)*1., np.concatenate(e)
def D(o, a, b, g):
    x = 100*((o[a][0]-o[a][1])-(o[b][0]-o[b][1])); w = np.array([[x[g & (cell == c)].sum(), (g & (cell == c)).sum()] for c in np.unique(cell)]); mu = w[:, 0].sum()/w[:, 1].sum(); return mu, (((w[:, 0]-mu*w[:, 1])**2).sum())**.5/w[:, 1].sum()
f = lambda x: f"{x[0]:+.1f}+-{x[1]:.1f}"
for sig in (7, 5):
    n = int((R["v"][:, 2] > sig*SG).sum())
    for rad in (1.5, 1.):
        o = {m: go(m, n, rad) for m in ("rival", "old1", "new1", "old2", "new2")}; P = (v >= 22.5) & (v < 24); print(f" list {n}, {rad} px, planted 22.5-24: {P.sum()}")
        for a, b in (("new1", "old1"), ("new2", "old2"), ("new1", "rival"), ("new2", "rival"), ("old1", "rival"), ("old2", "rival")):
            print(f"  {a}-{b}: {f(D(o, a, b, P))} | frames "+" ".join(f"{D(o, a, b, P & (fr == s))[0]:+.1f}" for s in T)+f" | half used in the fit {f(D(o, a, b, P & (half == 0)))} other half {f(D(o, a, b, P & (half == 1)))} | bluer than .3 {f(D(o, a, b, P & (col < .3)))} redder {f(D(o, a, b, P & (col >= .3)))}")
        if rad == 1.5:
            for m in o: print(f"  {m:5s} brightness error median/scatter: "+"  ".join(f"{lo}: {np.nanmedian(o[m][2][g]):+.2f}/{1.4826*np.nanmedian(abs(o[m][2][g]-np.nanmedian(o[m][2][g]))):.2f}" for lo in np.arange(20.5, 24, .5) for g in [(v >= lo) & (v < lo+.5)] if g.sum() > 20))
print(" planted position offsets from whole pixels, mean abs:", np.abs(xy-np.rint(xy)).mean().round(3))
