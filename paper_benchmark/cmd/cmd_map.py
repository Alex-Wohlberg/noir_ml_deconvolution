"""cmd_map.py draw | planted    the CMD of cmd_updated.py with the star map on our side: the map (trained on all stars) picks the sources and their positions, the 3x3 light in both
filters still comes from the four-run average. A source needs a map peak above the value that gives the 5 sigma list (48,585 sources). Rival unchanged, no map."""
import sys, io, glob, contextlib; from pathlib import Path; H = Path(__file__).resolve().parent; M = H.parents[1]; sys.path[:0] = [str(H), str(H.parent/"pointmap"), str(M)]
import numpy as np; from scipy.ndimage import uniform_filter, maximum_filter, gaussian_filter; from scipy.spatial import cKDTree
PM = H.parent/"pointmap/all"; Qm = lambda lim, s: np.mean([np.load(f, mmap_mode="r")[s] for f in sorted(glob.glob(str(PM/f"real_{lim}_*.npy")))], 0).astype(float)
def draw():
    with contextlib.redirect_stdout(io.StringIO()): import cmd_updated as U
    from benchmark_eval import sky_stats; import matplotlib.pyplot as plt; import json
    C, mad, z = U.C, U.mad, U.z; B = {b: C.load_band(b, H/"avg4", "m32_fullj_sc") for b in C.BANDS}; co = B["f555w"]["corners"]; bx, sg = {}, {}
    for b in C.BANDS: bx[b] = np.stack([9*uniform_filter(t.astype(float)-sky_stats(t)[0], 3) for t in B[b]["cubes"]["ours"]]); sg[b] = np.array([sky_stats(t)[1] for t in B[b]["cubes"]["observed"]])
    def mapped(lim):
        rows = []
        for t, (q, (i, j)) in enumerate(zip(Qm(lim, 0), co)):
            p = q[0]; g = gaussian_filter(p, .5); y, x = np.nonzero((g >= maximum_filter(g, 3)) & (g > .005)); k = (y > 3) & (y < 124) & (x > 3) & (x < 124); y, x = y[k], x[k]; W = [(d, e) for d in (-1, 0, 1) for e in (-1, 0, 1)]; s = sum(p[y+d, x+e] for d, e in W)
            X = x+sum(p[y+d, x+e]*(q[2][y+d, x+e]+e) for d, e in W)/s; Y = y+sum(p[y+d, x+e]*(q[3][y+d, x+e]+d) for d, e in W)/s; iy, ix = np.rint(Y).astype(int).clip(4, 123), np.rint(X).astype(int).clip(4, 123); f = {b: bx[b][t, iy, ix] for b in C.BANDS}
            rows.append(np.c_[X+j, Y+i, g[y, x], *[f[b]/B[b]["scale_a"] for b in C.BANDS], *[np.sign(f[b])*f[b]**2*B[b]["npsf2"]/sg[b][t]**2 for b in C.BANDS]])
        c = np.concatenate(rows); c = c[c[:, 2] >= np.sort(c[:, 2])[-48585]]; m = lambda f, b: -2.5*np.log10(np.where(f > 0, f, np.nan)/U.P[b]["exptime"])+U.P[b]["stmag_zp"]; return dict(p=c[:, :2], b=m(c[:, 3], "f435w"), v=m(c[:, 4], "f555w"), db=c[:, 5], dv=c[:, 6])
    D = {"map": mapped("28"), "map to 24.5": mapped("24.5"), "plain": U.D["ours"], "rival": U.D["rival"]}
    for cut in (470, 100):
        S = {}
        for n, c in D.items(): s = dict(b=0, v=0) if n == "rival" else z; b, v = c["b"]-s["b"], c["v"]-s["v"]; k = (c["db"]*10**(.8*s["b"]) >= cut) & (c["dv"]*10**(.8*s["v"]) >= cut) & np.isfinite(b+v); S[n] = (b[k]-v[k], v[k], c["p"][k])
        print(f"\ndchi2 >= {cut}")
        for n, (c, v, p) in S.items(): print(f"  {n:12s} {len(c):6d} stars, spread {mad(c):.3f}, clump {np.round(U.cmd_mode(c, v), 2)}, pairs closer than 1.5 px {len(cKDTree(p).query_pairs(1.5))}, per half mag from 18.5 {np.histogram(v, np.arange(18.5, 24.1, .5))[0].tolist()}")
        a, b = S["map"], S["plain"]; d1 = cKDTree(b[2]).query(a[2])[0] > 1.5; d2 = cKDTree(a[2]).query(b[2])[0] > 1.5; print(f"  only in map list {d1.sum()}, only in plain list {d2.sum()}")
        ac, am = [np.concatenate([S[n][q] for n in ("plain", "rival")]) for q in (0, 1)]; xl, yl = np.percentile(ac, [1, 99]), np.percentile(am, [1, 99]); xp, yp = .12*np.ptp(xl), .06*np.ptp(yl); fig, ax = plt.subplots(1, 2, figsize=(9, 7.2), sharex=True, sharey=True)       # same axes as cmd_updated
        for q, (n, lab) in zip(ax, (("map", "DECONVOLUTION  (this work, with star map)"), ("rival", "REFERENCE DECONVOLUTION  (l160 / l640)"))):
            c, v, _ = S[n]; q.scatter(c, v, s=7 if cut == 470 else 4, c="k", alpha=.45 if cut == 470 else .35, linewidths=0, rasterized=True); q.set_xlabel("F435W $-$ F555W"); q.set_title(lab, fontsize=10, loc="left", pad=20); q.text(0, 1.012, f"{len(c):,} stars    colour MAD {mad(c):.3f}", transform=q.transAxes, fontsize=8.5, color="0.3"); q.tick_params(direction="in", top=True, right=True)
        ax[0].set_ylabel("F555W"); ax[0].set_xlim(xl[0]-xp, xl[1]+xp); ax[0].set_ylim(yl[1]+yp, yl[0]-yp); fig.suptitle(f"M32 / HST ACS-HRC  --  colour-magnitude diagram   (matched-filter cut $\\Delta\\chi^2 \\geq {cut}$ in both filters)", fontsize=10)
        fig.text(.5, .008, "Left: sources and positions from the star map, brightness from the 4-run average. Both panels on the reference's zero points. Magnitude axis is INSTRUMENTAL (~4.4 mag offset).", ha="center", va="bottom", fontsize=6.5, color="0.4"); fig.tight_layout(rect=(0, .02, 1, .98)); fig.savefig(H/f"cmd_map_{cut}.png", dpi=180); plt.close(fig)
def planted():
    import score_all as Z; sys.path.insert(0, str(M/"overnight/retrain")); import score_retrain as R; S = (1, 2, 3, 4); A4 = ("cmd_xb_cross", ("", "_s10", "_s11", "_s12")); T = {s: dict(np.load(R.D/f"m32_ast/ast{s}_stars.npz")) for s in S}
    cat = {(a, s): R.catalogue(x, s) for a, x in (("plain", A4), ("rival", "rival")) for s in (0, *S)}; zp = {a: R.zeros(cat, a, S, T) for a in ("plain", "rival")}; zp["map"] = zp["plain"]; th = None; mg = lambda f, b: -2.5*np.log10(np.clip(f, 1e-9, None)/R.MT[b]["photometry"]["exptime"])+R.MT[b]["photometry"]["stmag_zp"]
    for s in (0, *S):
        im = {b: R.mosaic(A4, s, b) for b in (R.B, R.V)}; c = Z.stars(Qm("28", s), R.CO, im[R.V]); i = np.rint(c[:, :2]).astype(int).clip(0, R.W-1); k = R.EDGE[i[:, 1], i[:, 0]]; c, i = c[k], i[k]; th = np.sort(c[:, 4])[-48585] if th is None else th; k = c[:, 4] >= th; c, i = c[k], i[k]; fb = 9*uniform_filter(im[R.B], 3)[i[:, 1], i[:, 0]]; t = np.array([R.TILE[a, b] for a, b in zip(i[:, 1]//128, i[:, 0]//128)])
        cat["map", s] = dict(p=c[:, :2], v=mg(c[:, 2], R.V), b=mg(fb, R.B), sv=c[:, 2]*R.MT[R.V]["normalization"]["scale_a"]/R.NO[R.V][t], sb=fb*R.MT[R.B]["normalization"]["scale_a"]/R.NO[R.B][t])
    al = lambda k: np.concatenate([T[s][k] for s in S]); v, x, y = al("v"), al("x"), al("y"); cell = (y//256).astype(int)*8+(x//256).astype(int); names = ("map", "plain", "rival")
    for N in (6126, 12233):
        o = {a: R.score(cat, a, S, T, zp[a], "vb", N) for a in names}; print(f"\nplanted stars, both filters, {N} sources each")
        for lo, hi in ((21, 25), (21, 22), (22, 22.5), (22.5, 23), (23, 24)):
            m = (v >= lo) & (v < hi); f = np.all([np.isfinite(o[a][3]) for a in names], 0) & m; J = lambda a, b: "%+.1f +- %.1f" % R.jack(lambda q: R.comp(o[a], m & q)-R.comp(o[b], m & q), cell); print(f"  {lo}-{hi}: found "+" ".join(f"{a} {R.comp(o[a], m):.1f}" for a in names)+f" | map-plain {J('map', 'plain')}, map-rival {J('map', 'rival')} | same stars n {f.sum()}, colour error median/scatter "+" ".join(f"{a} {np.median(o[a][3][f]):+.3f}/{R.A.mad(o[a][3][f]):.3f}" for a in names if f.sum() > 20))
if __name__ == "__main__": dict(draw=draw, planted=planted)[sys.argv[1]]()
