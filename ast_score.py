"""
ast_score.py

Depth, false detections and colour error of our solver and the rival's method,
from artificial stars added to the REAL frames (ast_make.py).

A star counts as recovered if a source lies within 1 px and within 1 mag of the
input (the criteria of Monachesi et al. 2011 for this field). The same test on
the CLEAN frame gives the fraction real stars would have passed anyway, and that
floor is divided out: (c-f)/(1-f).

FAIR COMPARISON. Both methods are detected the same way (local maxima, 3x3 flux
minus own sky, significance against the OBSERVED noise) and then cut to the SAME
CATALOGUE SIZE on the clean frame. The real stars are the same for both, so at
equal size the more complete catalogue is also the one with fewer false sources.
  V-only     detected in F555W alone, F435W measured there (depth)
  both-band  ranked by the weaker of the two significances (what a CMD uses)
"extra" is the net number of additional sources within 6 px of a test star,
beyond the star itself: positive = fragments, negative = neighbours lost.

Usage: python ast_score.py [--seeds 1,2,3,4] [--methods ours,rival] [--ours-dir DIR] [--ours-seeds 10,11,12]
"""
import argparse, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter
from scipy.spatial import cKDTree
from benchmark_eval import sky_stats
from cmd_two_band import PSF
from red_pnp_deconvolve import TorchNorm, load_kernel
import torch
from rl_rival import D
R = Path("/home/alex/noir_ml/results/cmd_fullframe"); BANDS = ("f435w", "f555w"); BINS = np.arange(21, 25, .5)
mad = lambda a: 1.4826*np.median(abs(a-np.median(a))) if len(a) else np.nan

def noise():
    out = {}
    for b in BANDS:
        d = D/f"m32_fullj_sc_{b}"; o = TorchNorm(json.loads((d/"norm.json").read_text())["observed"]).inverse(torch.from_numpy(np.load(d/"val_observed.npy")).double()).numpy()[:, 0]
        p = np.asarray(load_kernel(PSF[b]), float); p /= p.sum(); out[b] = np.array([sky_stats(t)[1] for t in o])/np.sqrt((p**2).sum())
    return out

def catalogue(job):
    """Every F555W local maximum of one method on one frame ('' = clean)."""
    method, seed, base, sig = job; flux, pk = {}, None; meta = {b: json.loads((D/f"m32_fullj_sc_{b}/meta.json").read_text()) for b in BANDS}; C = meta["f555w"]["corners"]
    for b in BANDS[::-1]:
        a = meta[b]["normalization"]["scale_a"]
        if method == "ours": im = np.mean([np.load(Path(f"{base[0]}{'_ast' if seed else ''}{seed}{x}")/b/"val_recon.npy") for x in base[1]], 0).reshape(-1, 128, 128)/a
        else: f = np.load(f"rl_out/{'ast'+str(seed) if seed else 'rl'}_{b}.npy").astype(float); im = np.stack([f[i:i+128, j:j+128] for i, j in C])
        im = im-np.array([sky_stats(t)[0] for t in im])[:, None, None]
        if pk is None:
            e = np.zeros((128, 128), bool); e[4:-4, 4:-4] = True; pk = np.nonzero((im >= maximum_filter(im, (0, 3, 3))) & (im > 0) & e)
        flux[b+"c"] = (9*uniform_filter(im, (0, 3, 3)))[pk]
        flux[b] = flux[b+"c"]*a/sig[b][pk[0]]
    c = np.array(C)[pk[0]]; P = {b: meta[b]["photometry"] for b in BANDS}
    m = {b: -2.5*np.log10(np.clip(flux[b+"c"], 1e-9, None)/P[b]["exptime"])+P[b]["stmag_zp"] for b in BANDS}
    return dict(p=np.c_[c[:, 1]+pk[2], c[:, 0]+pk[1]].astype(float), v=m["f555w"], b=m["f435w"], sv=flux["f555w"], sb=flux["f435w"])

def match(c, k, t, zp):
    """Index of the source that recovers each test star, or -1."""
    q = np.flatnonzero(k); d, j = cKDTree(c["p"][q]).query(np.c_[t["x"], t["y"]]); j = q[np.minimum(j, len(q)-1)]
    return np.where((d <= 1) & (abs(c["v"][j]-zp-t["v"]) < 1), j, -1)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", default="1,2,3,4"); ap.add_argument("--methods", default="ours,rival"); ap.add_argument("--ours-dir", default=str(R/"cmd_bands_full_joint_sc")); ap.add_argument("--ours-seeds", default="", help="also average the ast_seeds.slurm reruns with these seeds, e.g. 10,11,12")
    a = ap.parse_args(); S = [int(s) for s in a.seeds.split(",")]; M = a.methods.split(","); sig = noise()
    runs = (a.ours_dir, [""]+[f"_s{q}" for q in a.ours_seeds.split(",") if q]); jobs = [(m, s, runs, sig) for m in M for s in [""]+S]
    with ProcessPoolExecutor(4) as ex: cats = dict(zip([j[:2] for j in jobs], ex.map(catalogue, jobs)))
    T = {s: dict(np.load(D/f"m32_ast/ast{s}_stars.npz")) for s in S}; v = np.concatenate([T[s]["v"] for s in S]); zp = {}
    for m in M:   # zero point from bright, well-recovered test stars
        e = {"v": [], "b": []}
        for s in S:
            c, t = cats[m, s], T[s]; g = t["v"] < 22; d, j = cKDTree(c["p"][c["sv"] > 10]).query(np.c_[t["x"], t["y"]][g]); j = np.flatnonzero(c["sv"] > 10)[j]; h = d <= 1
            for x in e: e[x].append((c[x][j]-t[x][g])[h])
        zp[m] = {x: np.median(np.concatenate(e[x])) for x in e}; print(f"{m}: zero points F555W {zp[m]['v']:+.3f}, F435W {zp[m]['b']:+.3f};  F555W local maxima on the clean frame {len(cats[m, '']['v'])}")
    rank = {"V-only": lambda c: c["sv"], "both-band": lambda c: np.minimum(c["sv"], c["sb"])}; ref = M[-1]; save = {}
    for mode, cuts in (("V-only", (10, 7, 5)), ("both-band", (10, 7, 5))):
        for cut in cuts:
            n = int((rank[mode](cats[ref, ""]) >= cut).sum()); print(f"\n=== {mode}, catalogues of {n} sources on the clean frame ({ref} at {cut} sigma)"); res = {}
            for m in M:
                r0 = rank[mode](cats[m, ""]); th = np.sort(r0)[-min(n, len(r0))]; K = {s: rank[mode](cats[m, s]) >= th for s in [""]+S}; hit, fl, ex, dc, dv = [], [], [], [], []
                for s in S:
                    c, t = cats[m, s], T[s]; j = match(c, K[s], t, zp[m]["v"]); hit.append(j >= 0); fl.append(match(cats[m, ""], K[""], t, zp[m]["v"]) >= 0); xy = np.c_[t["x"], t["y"]]
                    cnt = lambda cc, k: cKDTree(cc["p"][k]).query_ball_point(xy, 6, return_length=True); ex.append(cnt(c, K[s])-cnt(cats[m, ""], K[""])-(j >= 0))
                    dv.append(np.where(j >= 0, c["v"][j]-zp[m]["v"]-t["v"], np.nan)); dc.append(np.where((j >= 0) & (c["sb"][j] > 0), c["b"][j]-c["v"][j]-zp[m]["b"]+zp[m]["v"]-t["b"]+t["v"], np.nan))
                res[m] = [np.concatenate(q) for q in (hit, fl, ex, dc, dv)]; print(f"  {m}: threshold {th:.1f} sigma; detections with test stars added {[int(K[s].sum()) for s in S]}")
            print("  F555W in     n " + "".join(f" | {m:>6s} compl (floor)  extra" for m in M) + (" | ours-rival       | colour error, common stars: " + " / ".join(M) if len(M) > 1 else ""))
            for lo in BINS:
                s = (v >= lo) & (v < lo+.5); row = f"  {lo:.1f}-{lo+.5:.1f} {s.sum():5d} "; cc = []
                for m in M:
                    h, f = res[m][0][s].mean(), res[m][1][s].mean(); cc.append((h-f)/(1-f)); row += f" | {cc[-1]:.3f}+-{(h*(1-h)/s.sum())**.5/(1-f):.3f} ({f:.2f}) {res[m][2][s].mean():+.2f}"; save[f"{mode}|{cut}|{m}|{lo}"] = (cc[-1], f, res[m][2][s].mean())
                if len(M) > 1:
                    d = res[M[0]][0][s]*1.-res[M[1]][0][s]; g = s & np.all([np.isfinite(res[m][3]) for m in M], 0); row += f" | {cc[0]-cc[1]:+.3f}+-{d.std()/s.sum()**.5:.3f}   | "; row += " / ".join(f"{np.median(res[m][3][g]):+.3f}+-{mad(res[m][3][g]):.3f}" for m in M)+f" (n {g.sum()})" if g.sum() > 5 else ""
                print(row)
            for m in M:   # magnitude where completeness crosses 50 %
                c = [save[f"{mode}|{cut}|{m}|{lo}"][0] for lo in BINS]; k = next((i for i in range(1, len(c)) if c[i] < .5 <= c[i-1]), None); print(f"  {m}: 50% complete at F555W " + (f"{BINS[k-1]+.25+.5*(c[k-1]-.5)/(c[k-1]-c[k]):.2f}" if k else "outside the tested range"))
    Path("rl_out/ast_score"+("_avg"+str(len(runs[1])) if len(runs[1]) > 1 else "")+".json").write_text(json.dumps(save, indent=1))
