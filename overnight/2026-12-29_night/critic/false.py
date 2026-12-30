"""Additions that enter the lists on the clean frame: real against simulated, colours, neighbours, other images."""
from lib import *
import simscore as Z, evidence as V
A = All(); n = A.n[0]; a = added(0); M = merge(n, a); th5 = np.sort(M["sv"])[-48585]; th7 = np.sort(M["sv"])[-30471]; L = M["add"] & (M["sv"] >= th5); print("thresholds", th5.round(2), th7.round(2), "in list", L.sum(), "7s", (M["add"] & (M["sv"] >= th7)).sum())
E = np.r_[np.full(len(n["v"]), 99.), a["E"]]; fr = np.r_[np.full(len(n["v"]), 1.), a["fr"]]; f = np.r_[np.zeros((len(n["v"]), 2)), a["f"]]
g = Z.setup("paper_benchmark/cache/field.npz"); im = np.load(Z.W/"desk_field.npy").astype(float); p0, f0 = V.peaks(im); k = f0[:, 1] > 0; p0, f0 = p0[k], f0[k]; c = np.load(Z.W/"cat_T3e.npz"); q = c["added"] & (c["E"] > 3); sp = np.c_[c["x"], c["y"]][q]; sf_ = c["f"][q]; sE = c["E"][q]; sfr = c["frac"][q]
rank = np.r_[f0[:, 1], .7*sf_[:, 1]]/881; n5 = int(48585*g["area"]); ins = g["ins"](np.r_[p0, sp]); th = np.sort(rank[ins])[-n5]; ls = (rank[len(p0):] >= th) & ins[len(p0):]; print("sim: list", n5, "threshold", th.round(2), "added in list", ls.sum(), "scaled to real area", int(ls.sum()/g["area"]))
Tq, Tv = g["T"], g["v"]; b = Tv < 25.5; d, j = cKDTree(Tq[b]).query(sp); print("sim additions in list with a star <25.5 within 1.5 px:", (d[ls] < 1.5).mean().round(3), "all candidates:", (d < 1.5).mean().round(3))
# is the star a NEW one: one-to-one, network peaks claim theirs first
v5 = Tv < 25.0; tt = Tq[v5]; dd, jj = cKDTree(p0[f0[:, 1]/881 > 2]).query(tt); free = np.ones(len(tt), bool)
pr = cKDTree(tt).query(p0[f0[:, 1]/881 > 2])[1]; free[pr] = False; d2, _ = cKDTree(tt[free]).query(sp); isnew = d2 < 1.5; print("sim additions in list with a star <25 within 1.5 px that no network peak claims:", isnew[ls].mean().round(3))
print("\nE bins: additions in list per 1024 field, real / sim, and share of sim ones that are new real stars")
for lo, hi in ((3, 3.5), (3.5, 4), (4, 5), (5, 7), (7, 99)): r = L & (E >= lo) & (E < hi); s = ls & (sE >= lo) & (sE < hi); print(f"  {lo}-{hi}: {r.sum()/4:.0f} / {s.sum()/g['area']/4:.0f}  new {isnew[s].mean():.2f} any {(d[s]<1.5).mean():.2f}")
def env(p, pn, sn): 
    big = [cKDTree(pn[(sn >= l) & (sn < h)]).query(p)[0] for l, h in ((20, 60), (60, 200), (200, 1e9))]; return big
for nm, p, pn, sn, area in (("real", M["p"][L], n["p"], n["sv"], 4), ("sim", sp[ls], p0, f0[:, 1]/881, g["area"]*4)):
    e = env(p, pn, sn); print(nm, "additions in list within 3 px of a star of S/N 20-60, 60-200, 200+, per 1024 field:", [round((x < 3).sum()/area) for x in e], "stars", [round(((sn >= l) & (sn < h)).sum()/area) for l, h in ((20, 60), (60, 200), (200, 1e9))])
print("\nF435W: share of additions in list with no F435W light, real", (f[L, 0] <= 0).mean().round(3), "sim", (sf_[ls, 0] <= 0).mean().round(3))
col = (M["b"]-M["v"]); sc = -2.5*np.log10(np.clip(sf_[:, 0], 1e-9, None)/np.clip(sf_[:, 1], 1e-9, None)*SC[1]/SC[0])
near = lambda x, v, vv: np.nan
nl = ~M["add"] & (M["sv"] >= th5)
for lo in (22.5, 23, 23.5):
    m = lambda z: z & (M["v"]-A.zp >= lo) & (M["v"]-A.zp < lo+.5); c1, c2 = col[m(L)], col[m(nl)]; med = np.median(c2); w = 1.; print(f"  V {lo}: colour outside +-1 mag of the network ridge: additions {(abs(c1-med) > w).mean():.3f} (n {len(c1)}), network stars {(abs(c2-med) > w).mean():.3f}")
sv_ = -2.5*np.log10(np.clip(sf_[:, 1], 1e-9, None)/SC[1]/1279)+S.MT[S.V]["photometry"]["stmag_zp"]
for lo in (22.5, 23, 23.5):
    m = ls & (sv_ >= lo) & (sv_ < lo+.5); c0 = -2.5*np.log10(np.clip(f0[:, 0], 1e-9, None)/np.clip(f0[:, 1], 1e-9, None)*SC[1]/SC[0]); med = np.median(c0[(rank[:len(p0)] >= th)]); print(f"  sim V {lo}: additions outside +-1 mag {(abs(sc[m]-med) > 1).mean():.3f} (n {m.sum()})")
np.savez(HERE/"clean_adds.npz", p=M["p"][L], E=E[L], fr=fr[L], f=f[L])
