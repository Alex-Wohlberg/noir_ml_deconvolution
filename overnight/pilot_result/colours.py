"""colours.py fit ARM FRAME | pilot | natural     UNPLANNED follow-up of the pilot frame: how good are the CMD colours of stars with odd colours, and does measuring on `solo` (each filter on its own) or the tied PSF fit remove the guessing?
Stars are always FOUND by the two small networks (F555W list of 30,471 on the clean frame); arms differ in the image that gives the light: cross (one run), solo (one run), avg4. The rival finds and measures by itself. tied = PSF fit to both observed frames (tau 0.5, as tied.py)."""
import os, sys, time, pickle; from pathlib import Path; H = Path(__file__).resolve().parent; os.environ["CAT_CACHE"] = str(H/"cache"); (H/"cache").mkdir(exist_ok=True); os.environ["FINAL"] = "1"; sys.dont_write_bytecode = True
sys.path[:0] = ["/home/alex/noir_ml/mycode/overnight/hybrid", "/home/alex/noir_ml/mycode/overnight/catalogue"]; os.chdir("/home/alex/noir_ml/mycode")
import numpy as np, hybrid as HY; from scipy.spatial import cKDTree; S = HY.S; M1 = HY.mosaic; NS, NL = 60000, 30471; NIGHT = Path("overnight/2026-12-28_night/small")
def mosaic(arm, s, b):
    if s == 91 and arm == "rival":
        f = np.load(f"overnight/pilot/rl_ast91_{b}.npy").astype(float); o = np.zeros((S.W, S.W))
        for i, j in S.CO: t = f[i:i+128, j:j+128]; o[i:i+128, j:j+128] = t-S.A.sky_stats(t)[0]
        return o
    if s == 91 and arm[0] == "small": return HY.desky(np.mean([np.load(NIGHT/f"sm_new_{r}_91.npy")[(S.B, S.V).index(b)].astype(float) for r in arm[1]], 0))
    if s == 91 and arm[1] == ("",): arm = (arm[0], ("_s0",))
    return M1(arm, s, b)
S.mosaic = HY.mosaic = mosaic; ARM = {"cross": ("cmd_xb_cross", ("",)), "solo": ("cmd_xb_solo", ("",)), "avg4": ("cmd_xb_cross", ("", "_s10", "_s11", "_s12"))}
def cat(a, s): return S.catalogue("rival", s) if a == "rival" else HY.hybrid(S.catalogue(("small", (1, 2)), s), ARM[a], s, "snap")
def load(a, s): return pickle.load(open(H/f"cache/{a}_{s}.pkl", "rb"))
SC = {"rival": (-.115, -.074)}      # image light / true light, mag (from bright planted stars); -.034, -.028 for ours
if __name__ == "__main__" and sys.argv[1] == "fit":
    import tiedfit as TF; a, s = sys.argv[2], int(sys.argv[3]); f = H/f"cache/{a}_{s}.pkl"
    if f.exists(): sys.exit()
    t0 = time.time(); c = cat(a, s); k = np.argsort(-c["sv"])[:NS]; x, y = c["p"][k].T; t = TF.tile_of(np.round(y), np.round(x)); n = TF.noise(); z = {}; zp = dict(zip("vb", SC.get(a, (-.034, -.028))))
    for b, q in ((S.V, "v"), (S.B, "b")): f0 = 10**(-.4*(np.nan_to_num(c[q][k], nan=40.)-zp[q]-TF.ZP[b])); z[q] = TF.fit(x.astype(float), y.astype(float), f0.astype(float), s, b, [.5], n[b][t], 0., kern="avg4")[.5]
    q = np.full(len(c["v"]), np.nan); q[k] = -2.5*np.log10(np.where(z["b"] > 0, z["b"], np.nan)/np.where(z["v"] > 0, z["v"], np.nan))+TF.ZP[S.B]-TF.ZP[S.V]
    c["tied"] = q; c["box"] = np.where((c["sb"] > 0) & (c["sv"] > 0), c["b"]-c["v"]-zp["b"]+zp["v"], np.nan); c["none_box"] = c["sb"] <= 0; w = np.zeros(len(q), bool); w[k] = z["b"] <= 0; c["none_tied"] = w; pickle.dump(c, open(f, "wb")); print(a, s, round(time.time()-t0), "s", flush=True)
def matched(a, s, t, vt):
    c, c0 = load(a, s), load(a, 0); th = np.sort(c0["sv"])[-NL]; q = dict(x=t["x"], y=t["y"], v=vt); zp = SC.get(a, (-.034, 0))[0]; return c, S.find(c, c["sv"] >= th, q, zp), c0, S.find(c0, c0["sv"] >= th, q, zp)
if __name__ == "__main__" and sys.argv[1] == "pilot":
    t = dict(np.load(S.D/"m32_ast/ast91_stars.npz")); K = t["kind"]; NAME = {0: "typical colour", 2: "F435W x0.4 (redder by 1.0)", 3: "F435W x2 (bluer by .75)", 5: "F555W x0.4 (bluer by 1.0)", 6: "F555W x2 (redder by .75)", 1: "no F435W at all"}
    with np.errstate(divide="ignore"): vt, bt = t["v"]-2.5*np.log10(t["kv"]), t["b"]-2.5*np.log10(t["kb"])
    col = bt-vt; cell = (t["y"]//256).astype(int)*8+(t["x"]//256).astype(int); P = (vt >= 22.5) & (vt < 24); R = {}
    print("list: the 30,471 best F555W sources of the clean frame. good = found and colour within 0.3 mag, chance removed; true F555W 22.5-24")
    for a in ("cross", "solo", "rival"):
        c, j, c0, j0 = matched(a, 91, t, vt)
        for w in ("box", "tied"):
            z = np.nanmedian(np.where(j >= 0, c[w][j], np.nan)[K == 7]-col[K == 7]); e = np.where(j >= 0, c[w][j], np.nan)-col-z; e0 = np.where(j0 >= 0, c0[w][j0], np.nan)-col-z; R[a, w] = dict(e=e, g=[(abs(e) < .3).astype(float), (abs(e0) < .3).astype(float)], f=[(j >= 0).astype(float), (j0 >= 0).astype(float)], ghost=(j >= 0) & (np.where(j >= 0, c[w][j], np.nan)-z-(t["b"]-t["v"]) < .7526), z=z)
    for k, n in NAME.items():
        m = P & (K == k); print(f"\n{n}, n {m.sum()}")
        for (a, w), r in R.items():
            h = m & np.isfinite(r["e"]); print(f"  {a:5s} {w:4s} found {S.comp(r['f'], m):5.1f}  "+(f"good {S.comp(r['g'], m):5.1f}  colour error median {np.median(r['e'][h]):+.3f} scatter {S.A.mad(r['e'][h]):.3f}" if k != 1 else f"of the found stars, reported with at least half a typical star's F435W light: {100*r['ghost'][m].sum()/max((r['f'][0][m] > 0).sum(), 1):.0f}%"))
    dif = lambda x, y, m: "%+.1f+-%.1f" % S.jack(lambda q: S.comp(R[x]["g"], m & q)-S.comp(R[y]["g"], m & q), cell); odd = P & np.isin(K, (2, 3, 5, 6)); print("\nfound with a good colour, method minus rival (same kind of colour):      typical colours      odd colours      odd, redder      odd, bluer")
    for x in (("cross", "box"), ("cross", "tied"), ("solo", "box"), ("solo", "tied")): y = ("rival", x[1]); print(f"  {x[0]} {x[1]:4s} "+"   ".join(dif(x, y, m) for m in (P & (K == 0), odd, P & np.isin(K, (2, 6)), P & np.isin(K, (3, 5)))))
    print("\npull toward the normal colour of that brightness: slope of colour error on (true colour - normal colour), kinds 0 2 3 5 6, reference 22.5-24")
    q = np.isin(K, (0, 2, 3, 5, 6)); import importlib; sys.path.insert(0, "overnight/pilot"); ct = importlib.import_module("pilot_make").ctyp; off = col-ct(vt)
    for lo, hi in ((22.5, 23), (23, 23.5), (23.5, 24)):
        m0 = q & (vt >= lo) & (vt < hi); ok = m0 & np.all([np.isfinite(r["e"]) for r in R.values()], 0); print(f"  F555W {lo}-{hi}, n {ok.sum()}: "+"  ".join("%s/%s %+.2f+-%.2f" % (*x, *S.jack(lambda u: np.polyfit(off[ok & u], np.clip(r["e"][ok & u], -1.5, 1.5), 1)[0], cell)) for x, r in R.items()))
if __name__ == "__main__" and sys.argv[1] == "natural":
    F = (1, 2, 3, 4); T = HY.load(F); al = lambda k: np.concatenate([T[s][k] for s in F]); v, col = al("v"), al("b")-al("v"); cell = (al("y")//256).astype(int)*8+(al("x")//256).astype(int); P = (v >= 22.5) & (v < 24); R = {}
    for a in ("avg4", "cross", "solo", "rival"):
        m = [matched(a, s, T[s], T[s]["v"]) for s in F]
        for w in ("box", "tied"): e = np.concatenate([np.where(j >= 0, c[w][j], np.nan) for c, j, _, _ in m])-col; z = np.nanmedian(e[(v > 20) & (v < 22)]); e0 = np.concatenate([np.where(j >= 0, c[w][j], np.nan) for _, _, c, j in m])-col-z; e = e-z; dv = np.concatenate([np.where(j >= 0, c["v"][j], np.nan) for c, j, _, _ in m])-v; R[a, w] = dict(e=e, dv=dv-np.nanmedian(dv[(v > 20) & (v < 22)]), g=[(abs(e) < .3).astype(float), (abs(e0) < .3).astype(float)])
    ok = np.all([np.isfinite(r["e"]) for r in R.values()], 0); print("frames 1-4 (ordinary planted stars), list 30,471; found with a good colour at 22.5-24, minus the rival's with the same fit; scatter on the same stars at 22, 22.5, 23, 23.5; F555W scatter at 21, 22, 23")
    for (a, w), r in R.items(): d = S.jack(lambda q: S.comp(r["g"], P & q)-S.comp(R["rival", w]["g"], P & q), cell); print(f"  {a:5s} {w:4s} good {S.comp(r['g'], P):.1f}  minus rival {d[0]:+.1f}+-{d[1]:.1f}  colour scatter "+" ".join(f"{S.A.mad(r['e'][ok & (v >= l) & (v < l+.5)]):.3f}" for l in (22, 22.5, 23, 23.5))+"  F555W scatter "+" ".join(f"{S.A.mad(r['dv'][ok & (v >= l) & (v < l+1)]):.3f}" for l in (21, 22, 23)))
