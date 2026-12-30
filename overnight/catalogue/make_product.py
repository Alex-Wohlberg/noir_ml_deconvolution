"""
make_product.py KIND(A|B)  ->  m32_cross_avg4_improved_KIND.npz / .csv   the clean-frame catalogue
Columns: x, y (px, F555W frame, 0-based pixel centres); f555w, f435w (magnitudes on the scale of the planted stars, VEGA ~ +4.55); err_f555w, err_f435w (from planted
stars of frames 1-2 at the same signal to noise: robust scatter of measured - true, crowding included); sn_f555w, sn_f435w; n_runs (how many of the 4 runs have their own
peak within 1 px); run_scatter_f555w / _f435w (relative scatter of the four brightnesses); repeatable = n_runs >= 3 and both scatters < 0.35;
colour_ok = F555W < 23 and sn_f435w > 5 (fainter colours are pulled toward the average); for B also colour_free: free-fit colour, noisier but with much less pull.
"""
from improved_catalogue import *
KIND = sys.argv[1] if len(sys.argv) > 1 else "B"
def runs(c, s):
    P_ = c["p"]; ix, iy = np.round(P_[:, 0]).astype(int), np.round(P_[:, 1]).astype(int); dd = []; q = {b: [] for b in BANDS}; n = noise(); nt = stitch(np.repeat(np.repeat((n[V]/n[B])[:, None, None], 128, 1), 128, 2))
    for k in range(4):
        im = {b: image(f"r{k}", s, b) for b in BANDS}; e = []
        for w in (.7, .4): d = G(im[V], w)+.5*nt*G(im[B], w); yy, xx = np.nonzero(tmax(d)); e.append(cKDTree(np.c_[subpix(d, yy, xx)]).query(P_)[0])
        dd.append(np.where(c["sv"] > 6, np.minimum(*e), e[0]))      # close pairs of bright stars need the sharper view
        for b in BANDS: q[b].append(box(im[b])[iy, ix])
    q = {b: np.array(a) for b, a in q.items()}; return (np.array(dd) <= 1).sum(0), {b: np.where(a.mean(0) > 0, a.std(0, ddof=1)/np.clip(a.mean(0), 1, None), 9.) for b, a in q.items()}
def errors(cats, zp):
    """robust |measured - true| of planted stars against S/N, both filters"""
    out = {}
    for b, k, sk in ((V, "v", "sv"), (B, "b", "sb")):
        sn, e = [], []
        for s in DEV: c, t = cats[s], stars(s); j = find(c, c["sv"] > 2, t, zp["v"], 1.); h = (j >= 0) & (c["f"+k][j] > 0) & (c[sk][j] > 1); sn.append(c[sk][j[h]]); e.append(c[k][j[h]]-zp[k]-t[k][h])
        sn, e = np.concatenate(sn), np.concatenate(e); ed = np.quantile(sn, np.linspace(0, 1, 13)); m = np.digitize(sn, ed[1:-1]); out[b] = np.array([np.median(np.log(sn[m == i])) for i in range(12)]), np.array([1.4826*np.median(abs(e[m == i])) for i in range(12)])
    return out
if __name__ == "__main__":
    cats = {s: catalogue(s, KIND) for s in (0,)+DEV}; zp = zeros(cats, DEV); E = errors(cats, zp); c = cats[0]; k = np.flatnonzero(c["sv"] >= 3); nr, rs = runs(c, 0)
    mag = lambda b: np.where(c["f"+b] > 0, c[b]-zp[b], np.nan)
    er = {b: np.interp(np.log(np.clip(c[s_], .5, None)), *E[b]) for b, s_ in ((V, "sv"), (B, "sb"))}
    out = dict(x=c["p"][:, 0], y=c["p"][:, 1], f555w=mag("v"), f435w=mag("b"), err_f555w=er[V], err_f435w=er[B], sn_f555w=c["sv"], sn_f435w=c["sb"], n_runs=nr, run_scatter_f555w=rs[V], run_scatter_f435w=rs[B], repeatable=(nr >= 3) & (rs[V] < .35) & (rs[B] < .35), colour_ok=(mag("v") < 23) & (c["sb"] > 5))
    if KIND == "B": z = np.load(CACHE/"fitB_0.npz"); fr = np.full(len(c["v"]), np.nan); f = with_fit(two("avg4", 0, 6.)[0], 0, "free"); fr = np.where((f["fb"] > 0) & z["k"], f["b"]-f["v"], np.nan); g = c["sv"] > 40; out["colour_free"] = fr-np.nanmedian((fr-(out["f435w"]-out["f555w"]))[g])
    o = np.argsort(-c["sv"][k]); out = {q: v[k][o] for q, v in out.items()}; f = HERE/f"m32_cross_avg4_improved_{KIND}"; np.savez(f"{f}.npz", **out)
    np.savetxt(f"{f}.csv", np.c_[tuple(out.values())], delimiter=",", header=",".join(out), comments="", fmt=["%.3f"]*2+["%.4f"]*4+["%.2f"]*2+["%d"]+["%.3f"]*2+["%d"]*2+(["%.4f"] if KIND == "B" else []))
    print(KIND, "sources", len(o), "zero points", zp); print("errors against S/N", {b: [(round(float(np.exp(a)), 1), round(float(e), 3)) for a, e in zip(*E[b])] for b in BANDS})
    riv = baseline("rival", 0); tr = cKDTree(riv["p"][riv["sv"] > 3]); P_ = np.c_[out["x"], out["y"]]; sup = tr.query(P_)[0] <= 1; print("clean frame: fraction with a rival source within 1 px, by F555W S/N and number of runs (chance about 0.07)")
    for lo, hi in ((3, 4), (4, 5), (5, 6.5), (6.5, 10), (10, 20), (20, 1e9)): g = (out["sn_f555w"] >= lo) & (out["sn_f555w"] < hi); print(f"  S/N {lo}-{hi:g}: "+"  ".join(f"{r} runs {sup[g & (out['n_runs'] == r)].mean():.2f} (n {int((g & (out['n_runs'] == r)).sum())})" for r in range(5) if (g & (out['n_runs'] == r)).sum() > 20)+f"  | repeatable {sup[g & out['repeatable']].mean():.2f} (n {int((g & out['repeatable']).sum())}), not {sup[g & ~out['repeatable']].mean():.2f}")
