"""Why does ranking by a joint PSF fit lose stars? Frames 1-2, list B."""
from improved_catalogue import *
S0 = (0,)+DEV; T = truth(DEV); v = T["v"]; n = noise(); c0 = {s: two("avg4", s, 6.)[0] for s in S0}; ref = {"cats": c0}; CFG = (("V", 1), ("both", 1), ("V", 2), ("both", 2))
def ranked(s, nm):
    c = c0[s]; z = np.load(CACHE/f"fitB_{s}.npz"); t = tile_of(np.round(c["p"][:, 1]), np.round(c["p"][:, 0])); f = {b: np.zeros(len(t)) for b in BANDS}
    for b in BANDS: f[b][z["k"]] = np.clip(z[f"{b}_{nm}"], 0, None)
    return make(*c["p"].T, f[V], f[B], f[V]/n[V][t], f[B]/n[B][t])
cs = {"image brightness": c0, "tied fit": {s: ranked(s, "tied") for s in S0}, "free fit": {s: ranked(s, "free") for s in S0}}
for k in ("tied fit", "free fit"): line("rank by "+k, cs[k], ref, T, CFG)
z0 = zeros(c0, DEV); J = {s: find(c0[s], c0[s]["sv"] > 6.3, stars(s), z0["v"], 1.) for s in DEV}
for k, c in cs.items():
    z = zeros(c, DEV); e, ib, dn = [], [], []
    for s in DEV: j, t = J[s], stars(s); h = j >= 0; d2 = cKDTree(c0[s]["p"][c0[s]["sv"] > 3]).query(c0[s]["p"][j], 2)[0][:, 1]; dn.append(np.where(h, d2, np.nan)); e.append(np.where(h & (c[s]["fv"][j] > 0), c[s]["v"][j]-z["v"]-t["v"], np.nan)); ib.append(np.where(h, c[s]["b"][j]-z["b"]-t["b"], np.nan))
    e, ib, dn = map(np.concatenate, (e, ib, dn)); w = np.isfinite(e) & np.isfinite(ib) & (abs(ib) < 5)
    print(f"{k:17s} F555W error scatter, neighbour <3 px / 3-5 / >5 px: "+"  ".join(f"{lo}: "+"/".join(f"{mad(e[w & (v >= lo) & (v < lo+1) & (dn >= a) & (dn < b)]):.3f}" for a, b in ((0, 3), (3, 5), (5, 99))) for lo in (21, 22, 23))+"  | correlation of F555W and F435W errors 22-23.5: %.2f"%np.corrcoef(np.clip(e[w & (v >= 22) & (v < 23.5)], -1, 1), np.clip(ib[w & (v >= 22) & (v < 23.5)], -1, 1))[0, 1])
