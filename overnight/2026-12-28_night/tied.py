"""tied.py fit METHOD FRAME | score     second half of task 5 (PLAN.md): CMD colours from a PSF fit of all listed stars at once to both OBSERVED frames, tied to the image brightness.
Settings fixed on 27 December (catalogue/improved_catalogue.py: tau 0.5, kappa 0, one sky pass more). Same PSF, same number of stars (60,000 with the highest F555W rank), same recipe for the combined method and the rival. Frames 101-104, UNPLANNED look.
Rule from the plan: pull toward the average colour at 22.5-24 falls by at least 0.05 and over 2 sigma, scatter at most 1.05 times."""
import os, sys; from pathlib import Path; H = Path(__file__).resolve().parent; os.environ["CAT_CACHE"] = str(H/"tied_cache"); (H/"tied_cache").mkdir(exist_ok=True); sys.dont_write_bytecode = True
sys.path[:0] = ["/home/alex/noir_ml/mycode/overnight/hybrid", "/home/alex/noir_ml/mycode/overnight/catalogue"]; os.chdir("/home/alex/noir_ml/mycode")
import numpy as np, hybrid as HY, test as X, time, pickle; S = HY.S; F = (101, 102, 103, 104); CF = H/"tied_cache/cats.pkl"; NS = 60000
def cats():
    if not CF.exists():
        o = {}
        for s in (0, *F): c = X.one(s)[1]; o["hyb", s], o["rival", s] = c["hyb"], c["rival"]
        pickle.dump(o, open(CF, "wb"))
    return pickle.load(open(CF, "rb"))
if __name__ == "__main__":
    cat = cats(); T = HY.load(F); zp = {a: S.zeros(cat, a, F, T) for a in ("hyb", "rival")}
if __name__ == "__main__" and sys.argv[1] == "fit":
    import tiedfit as TF; a, s = sys.argv[2], int(sys.argv[3]); c = cat[a, s]; k = np.argsort(-c["sv"])[:NS]; x, y = c["p"][k].T; t = TF.tile_of(np.round(y), np.round(x)); n = TF.noise(); z = {"k": k}; t0 = time.time()
    for b, q in ((S.V, "v"), (S.B, "b")): f0 = 10**(-.4*(np.nan_to_num(c[q][k], nan=40.)-zp[a][q]-TF.ZP[b])); z[b] = TF.fit(x.astype(float), y.astype(float), f0.astype(float), s, b, [.5], n[b][t], 0., kern="avg4")[.5]; z[b+"0"] = f0; print(a, s, b, round(time.time()-t0), "s; fit/image light at the brightest 2000:", round(float(np.median(z[b][:2000]/f0[:2000])), 4), flush=True)
    np.savez(H/f"tied_cache/fit_{a}_{s}.npz", **z)
if __name__ == "__main__" and sys.argv[1] == "score":
    al = lambda k: np.concatenate([T[s][k] for s in F]); v, col = al("v"), al("b")-al("v"); cell = (al("y")//256).astype(int)*8+(al("x")//256).astype(int); P = (v >= 22.5) & (v < 24); import tiedfit as TF; dz = TF.ZP[S.B]-TF.ZP[S.V]; C = {}
    for (a, s), c in cat.items():
        z = np.load(H/f"tied_cache/fit_{a}_{s}.npz"); q = np.full(len(c["v"]), np.nan); g = (z[S.B] > 0) & (z[S.V] > 0); q[z["k"][g]] = -2.5*np.log10(z[S.B][g]/z[S.V][g])+dz; C[a, s, "tied"] = q; C[a, s, "box"] = np.where((c["sb"] > 0) & (c["sv"] > 0), c["b"]-c["v"], np.nan)
    for nm in ("F555W, 7 sigma", "F555W, 5 sigma"):
        N = S.LISTS[nm][1]; E, O = {}, {}
        for a in ("hyb", "rival"):
            th = np.sort(cat[a, 0]["sv"])[-N]; J = {s: (S.find(cat[a, s], cat[a, s]["sv"] >= th, T[s], zp[a]["v"]), S.find(cat[a, 0], cat[a, 0]["sv"] >= th, T[s], zp[a]["v"])) for s in F}
            for w in ("box", "tied"):
                d = np.concatenate([np.where(J[s][0] >= 0, C[a, s, w][J[s][0]], np.nan) for s in F])-col; br = (v > 20) & (v < 22); z0 = np.nanmedian(d[br]); d0 = np.concatenate([np.where(J[s][1] >= 0, C[a, 0, w][J[s][1]], np.nan) for s in F])-col; E[a, w] = d-z0; O[a, w] = [(abs(d-z0) < .3).astype(float), (abs(d0-z0) < .3).astype(float)]
        ok = np.all([np.isfinite(e) for e in E.values()], 0); mad = S.A.mad; print(f"\n{nm}: found in F555W with a colour within 0.3 mag, 22.5-24: "+"  ".join(f"{a}/{w} {S.comp(O[a, w], P):.1f}" for a, w in E)); dif = lambda a, b, m: "%+.1f+-%.1f" % S.jack(lambda q: S.comp(O[a], m & q)-S.comp(O[b], m & q), cell)
        for m, l in ((P, "all"), (P & (col < .3), "blue"), (P & (col >= .3), "red")): print(f"  {l:5s} hyb-rival box {dif(('hyb', 'box'), ('rival', 'box'), m)}  tied {dif(('hyb', 'tied'), ('rival', 'tied'), m)}  best rival: hyb/tied - rival/box {dif(('hyb', 'tied'), ('rival', 'box'), m)}  hyb tied-box {dif(('hyb', 'tied'), ('hyb', 'box'), m)}")
        print("  scatter, same stars: "+" | ".join(f"{l}: "+" ".join(f"{a}/{w} {mad(E[a, w][ok & (v >= l) & (v < l+.5)]):.3f}" for a, w in E) for l in (21, 22, 22.5, 23, 23.5)))
        for lo, hi in ((22.5, 24), (22.5, 23.5)):
            m = ok & (v >= lo) & (v < hi); sl = lambda k, q: np.polyfit(col[m & q], np.clip(E[k][m & q], -1, 1), 1)[0]; print(f"  pull toward the average colour {lo}-{hi}, n {m.sum()}: "+"  ".join(f"{a}/{w} {sl((a, w), m):+.3f}" for a, w in E)+"   change by the tied fit: "+"  ".join("%s %+.3f+-%.3f" % (a, *S.jack(lambda q: sl((a, "tied"), q)-sl((a, "box"), q), cell)) for a in ("hyb", "rival"))+f"   scatter ratio tied/box: "+"  ".join(f"{a} {mad(E[a, 'tied'][m])/mad(E[a, 'box'][m]):.3f}" for a in ("hyb", "rival")))
