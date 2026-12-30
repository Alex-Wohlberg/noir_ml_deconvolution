"""score_short.py   task 2 (rule: PLAN.md): the solve cut at 145, 100, 80 iterations, or at 80 with a 9-step finish (s89), against iteration 450 of the SAME run. 8 real tiles, clean frame, 2 seeds.
Light = 3x3 box at the RIVAL's star positions (favours neither side), bins by the rival's own magnitude. The 4 GPU runs of the same tiles show how far two full runs differ anyway."""
import sys; sys.path.insert(0, "/home/alex/noir_ml/mycode/overnight/retrain"); sys.dont_write_bytecode = True
import numpy as np, score_retrain as S; from pathlib import Path; from scipy.ndimage import uniform_filter; from scipy.spatial import cKDTree
import lists as LL
H = Path(__file__).resolve().parent; CUT = ("it145", "it100", "s89", "it80"); BD = (S.V, S.B); z = {(b, s): np.load(H/f"short/{b}_{s}.npz") for b in BD for s in (1, 2)}; TL = list(z[S.V, 1]["tiles"]); CO = [S.CO[t] for t in TL]
print("network calls:", {k: int(z[S.V, 1]["calls"+k.replace("it", "").replace("s89", "89")]) for k in (*CUT, "full")})
sky = lambda t: t-S.A.sky_stats(t)[0]; pre = lambda a, b: np.stack([sky(t.astype(float)/S.MT[b]["normalization"]["scale_a"]) for t in a])
IM = {(k, s, b): pre(z[b, s][k], b) for k in (*CUT, "full") for s in (1, 2) for b in BD}
for r, n in enumerate(("", "_s10", "_s11", "_s12")):
    for b in BD: IM["gpu", r, b] = pre(np.load(S.A.R/f"cmd_xb_cross{n}/{b}/val_recon.npy").reshape(-1, 128, 128)[TL], b)
c = S.catalogue("rival", 0); p = np.rint(c["p"]).astype(int); tid = np.full(len(p), -1)
for a, (i, j) in enumerate(CO): tid[(p[:, 1]//128 == i//128) & (p[:, 0]//128 == j//128)] = a
k = tid >= 0; q = p[k]; t = tid[k]; mv, mb = c["v"][k]+.115, c["b"][k]; sv, sb = c["sv"][k], c["sb"][k]; print(k.sum(), "rival sources in the 8 tiles;", (mv < 19).sum(), "brighter than 19")
mag = lambda f, b: -2.5*np.log10(np.where(f > 0, f, np.nan)/S.MT[b]["photometry"]["exptime"])+S.MT[b]["photometry"]["stmag_zp"]
L = {key: mag(9*uniform_filter(im, (0, 3, 3))[t, q[:, 1]%128, q[:, 0]%128], key[2]) for key, im in IM.items()}; med = lambda x: np.nanmedian(x); mad = lambda x: 1.4826*np.nanmedian(abs(x-np.nanmedian(x)))
zb = med(mb[(mb > 19) & (mb < 22) & (sb > 10)]-L["gpu", 0, S.B][(mb > 19) & (mb < 22) & (sb > 10)]); BM = {S.V: mv, S.B: mb-zb}; ok = {S.V: sv > 5, S.B: sb > 5}; E = np.arange(21, 24, .5)
pool = lambda f: np.concatenate([f(s) for s in (1, 2)]); se = lambda x: 1.25*mad(x)/np.isfinite(x).sum()**.5
print("known answer: gpu run 1 against itself +0.03 mag ->", round(med((L["gpu", 0, S.V]+.03)-L["gpu", 0, S.V]), 4), "| laptop full against GPU full, F555W 21-23", round(med((pool(lambda s: L["full", s, S.V]-np.nanmean([L["gpu", r, S.V] for r in range(4)], 0)))[np.tile((mv > 21) & (mv < 23) & (sv > 5), 2)]), 4))
for b in BD:          # added 29 December: this check would have caught the wrong filter label
    q0 = np.mean([IM["full", s, b].mean() for s in (1, 2)])/np.mean([IM["gpu", r, b].mean() for r in range(4)]); print(b, "mean light, laptop full / GPU full:", round(float(q0), 3)); assert abs(q0-1) < .05, "laptop runs do not reproduce the GPU runs"
V = {}
for b in BD:
    print(f"\n{b}: median brightness change in mag against iteration 450 of the same run (error)     bins 21.0 21.5 ... 23.5     n = "+" ".join(str(int((ok[b] & (BM[b] >= e) & (BM[b] < e+.5)).sum())) for e in E))
    for cu in CUT: r = [pool(lambda s: (L[cu, s, b]-L["full", s, b])[ok[b] & (BM[b] >= e) & (BM[b] < e+.5)]) for e in E]; V[cu, b] = [med(x) for x in r]; print(f"  {cu:6s}"+"  ".join(f"{med(x):+.4f}({se(x):.4f})" for x in r))
    r = [np.concatenate([(L["gpu", i, b]-L["gpu", j, b])[ok[b] & (BM[b] >= e) & (BM[b] < e+.5)] for i, j in ((0, 1), (2, 3))]) for e in E]; print("  two full GPU runs  "+"  ".join(f"{med(x):+.4f}({se(x):.4f})" for x in r))
    print("  scatter between seeds, relative to full (laptop full; GPU pairs 01,23,02,13 in mag)")
    ref = [mad((L["full", 1, b]-L["full", 2, b])[ok[b] & (BM[b] >= e) & (BM[b] < e+.5)]) for e in E]; print("    full (mag) "+" ".join(f"{x:.3f}" for x in ref)+"   GPU "+" ".join(f"{np.mean([mad((L['gpu', i, b]-L['gpu', j, b])[ok[b] & (BM[b] >= e) & (BM[b] < e+.5)]) for i, j in ((0, 1), (2, 3), (0, 2), (1, 3))]):.3f}" for e in E))
    m = ok[b] & (BM[b] >= 21) & (BM[b] < 24); rng = np.random.default_rng(0)
    for cu in CUT:
        x, y = (L[cu, 1, b]-L[cu, 2, b])[m], (L["full", 1, b]-L["full", 2, b])[m]; g = [mad(x[i])/mad(y[i]) for i in (rng.integers(0, len(x), len(x)) for _ in range(300))]; V[cu, "sc", b] = mad(x)/mad(y); print(f"    {cu:6s} ratio 21-24 {mad(x)/mad(y):.3f} +- {np.std(g):.3f}   per bin "+" ".join(f"{mad((L[cu, 1, b]-L[cu, 2, b])[ok[b] & (BM[b] >= e) & (BM[b] < e+.5)])/a:.2f}" for e, a in zip(E, ref)))
print("\ncolour change (F435W-F555W) against iteration 450, stars with both S/N > 5")
for cu in CUT:
    col = lambda k, s: L[k, s, S.B]-L[k, s, S.V]; o = []
    for lo, hi in ((21, 22), (22, 23), (23, 24)): x = pool(lambda s: (col(cu, s)-col("full", s))[(sv > 5) & (sb > 5) & (mv >= lo) & (mv < hi)]); o.append(x)
    V[cu, "col"] = med(o[2]); print(f"  {cu:6s}"+"  ".join(f"{a}: {med(x):+.4f}({se(x):.4f})" for a, x in zip(("21-22", "22-23", "23-24"), o)))
def cat(k, s):
    out = []
    for a in range(8):
        im = IM[k, s, S.V][a]; r = LL.peaks(im, .7); i = np.rint(r["p"]).astype(int).clip(0, 127); g = np.all((i > 3) & (i < 124), 1) & (r["f"] > 0); out.append(np.c_[r["p"][g]+[CO[a][1], CO[a][0]], r["f"][g], np.full(g.sum(), a)])
    o = np.concatenate(out); nz = S.NO[S.V][np.array(TL)[o[:, 3].astype(int)]]; return o, o[:, 2]*S.MT[S.V]["normalization"]["scale_a"]/nz
print("\nrival's F555W stars (S/N > 7, away from tile edges) found within 1.5 px and 1 mag, lists of equal length, in per cent")
e = np.all((q % 128 > 3) & (q % 128 < 124), 1) & (sv > 7); N = {"7 sigma": round(30471*8/256*1.0), "5 sigma": round(48585*8/256)}
for nm, n in N.items():
    for k_, s_ in [("gpu", (0, 1, 2, 3)), ("full", (1, 2))]+[(u, (1, 2)) for u in CUT]:
        h = []
        for s in s_: o, sn = cat(k_, s); th = np.sort(sn)[-min(n, len(sn))]; o = o[sn >= th]; d, j = cKDTree(o[:, :2]).query(c["p"][k][e]); dm = mag(o[j, 2], S.V)-c["v"][k][e]; h.append((d <= 1.5) & (abs(dm-np.nanmedian(dm[d < 1])) < 1))
        V[k_, nm] = 100*np.mean([x.mean() for x in h]); print(f"  {nm} {k_:6s} {V[k_, nm]:.2f}  per run "+" ".join(f"{100*x.mean():.2f}" for x in h))
print("\nbright stars (rival < 19): 3x3 light in mag below the rival's, F555W; dim = more than 0.3"); m = np.flatnonzero(mv < 19); off = np.nanmedian(L["gpu", 0, S.V][(mv > 19.5) & (mv < 21)]-mv[(mv > 19.5) & (mv < 21)])
for i in m: print(f"  tile {TL[t[i]]:3d} mag {mv[i]:.2f}  "+"  ".join(f"{k_} "+"/".join(f"{L[k_, s, S.V][i]-off-mv[i]:+.2f}" for s in ((0, 1, 2, 3) if k_ == 'gpu' else (1, 2))) for k_ in ("gpu", "full", "it145", "it100", "it80", "s89")))
print("\nRULE (each must hold; medians without their errors, as written)")
for cu in CUT:
    a = max(abs(x) for b in BD for x in V[cu, b]); g = {"largest brightness change < 0.02": (a, a < .02), "colour change 23-24 < 0.02": (abs(V[cu, "col"]), abs(V[cu, "col"]) < .02), "scatter ratio <= 1.05 (worse filter)": (max(V[cu, "sc", b] for b in BD), max(V[cu, "sc", b] for b in BD) <= 1.05), "stars lost <= 1 point": (max(V["full", n]-V[cu, n] for n in N), max(V["full", n]-V[cu, n] for n in N) <= 1)}
    print(f"  {cu:6s} {'PASS' if all(x[1] for x in g.values()) else 'FAIL'}  "+"  ".join(f"{n}: {x[0]:.4f} {'ok' if x[1] else 'NO'}" for n, x in g.items()))
