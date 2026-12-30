"""
score_real.py CUT EXPONENT SMOOTH - the star-list network on the REAL frame. ONE look; the three settings come from score_sim.py (tune field).
Scored on the planted stars like avg4 (xb_score.run): same list sizes on the clean frame, 1 mag, chance matches removed, every
method with the same sub-pixel centring. The network only ORDERS the peaks of avg4 and of the rival ("+rank"); "cat" is its own list.
Validity checks from RULES.md: planted against real stars, oddly coloured stars (frame 91, rival's peaks), a 3% wider or narrower PSF.
Needs XB_CACHE (folder for the peak lists).
"""
import json, os, pickle, sys
from pathlib import Path
import numpy as np, torch
from scipy.ndimage import zoom
from scipy.spatial import cKDTree
import net as M, lists as L, xb_score as X, ast_score as A, ast_diagnose as G
from benchmark_eval import sky_stats
from rl_rival import D, FILES, rd
torch.set_num_threads(2); S = M.S; C = Path(os.environ["XB_CACHE"]); BN = ("f435w", "f555w"); W = 2048; CK = Path(os.environ.get("CK", M.H/"overnight/arch_v2"))     # CK: only for testing this script with untrained weights
MT = {b: json.loads((D/f"m32_fullj_sc_{b}/meta.json").read_text()) for b in BN}; P = MT["f555w"]["photometry"]; CO = MT["f555w"]["corners"]
g = np.arange(W) % 128; g = (g < 4) | (g >= 124); EDGE = np.ones((W, W), bool); EDGE[g] = False; EDGE[:, g] = False
def frame(s):
    o = []
    for b in BN: n = MT[b]["normalization"]; im = rd(D/f"m32_ast/ast{s}_{b}.fits" if s else FILES[b][0]); o.append(n["scale_a"]*(im-n["observed_clipped_median"])+n["target_median"])
    return torch.tensor(np.stack(o), dtype=torch.float32)[None]
@torch.no_grad()
def star_map(s, kind="cat"):
    f = C/f"{kind}_{s or 'clean'}.npy"
    if not f.exists():
        c = torch.load(CK/f"ck_{kind}_1.pt", weights_only=False); n = M.Net(kind); n.load_state_dict(c["e"]); x = M.filters(frame(s)); Z = []
        for i in range(0, W, 512): a, b = max(0, i-48), min(W, i+560); Z.append(n(x[:, :, a:b])[0, :, i-a:i-a+512])
        np.save(f, torch.cat(Z, 1).numpy())
    return np.load(f)
def image(m, s):
    """F555W deconvolved frame, counts, own sky removed tile by tile."""
    if m == "rival": f = np.load(M.H/(f"overnight/pilot/rl_ast91_f555w.npy" if s == 91 else f"rl_out/{'ast'+str(s) if s else 'rl'}_f555w.npy")).astype(float); T = np.stack([f[i:i+128, j:j+128] for i, j in CO])
    else: T = np.mean([np.load(A.R/f"cmd_xb_cross{'_ast' if s else ''}{s}{r}/f555w/val_recon.npy") for r in ("", "_s10", "_s11", "_s12")], 0).reshape(-1, 128, 128)/MT["f555w"]["normalization"]["scale_a"]
    o = np.zeros((W, W))
    for t, (i, j) in zip(T, CO): o[i:i+128, j:j+128] = t-sky_stats(t)[0]
    return o
def fin(c, f, r): i = np.rint(c).astype(int).clip(0, W-1); k = EDGE[i[:, 1], i[:, 0]] & (f > 0); return dict(p=c[k], v=(-2.5*np.log10(np.clip(f, 1e-9, None)/P["exptime"])+P["stmag_zp"])[k], sv=r[k], f=f[k])
def build(cut, e, sm, frames):
    cats = {}; K = S.SIGMA_DET[1]/S.SCALE[1]
    for s in frames:
        c, dup = L.dedupe(L.claims(star_map(s))); cats["cat", s] = dict(fin(c["p"], np.sinh(c["av"])*K, L.score_of(c, cut)))
        for m in (("rival",) if s == 91 else ("avg4", "rival")):
            q = L.peaks(image(m, s), sm); w = L.nearby(c["mass"], q["p"]); cats[m, s] = fin(q["p"], q["f"], q["f"]); cats[m+"+rank", s] = fin(q["p"], q["f"], q["f"]*w**e); cats["w "+m, s] = fin(q["p"], q["f"], w)
        z = M.flux(torch.tensor(star_map(s, "mean")))[1].double().numpy(); q = L.peaks(z, sm); cats["mean", s] = fin(q["p"], q["f"]*K, q["f"]*K)      # control: same sky, size and training, ordinary image output
        print(f"frame {s or 'clean'}: duplicates merged {100*dup:.2f}%", flush=True)
    return cats
def zeros(cats, m, S4):
    e = []
    for s in S4: c, t = cats[m, s], T[s]; q = np.flatnonzero(c["v"] < 23); k = (t["v"] < 22) & (t["v"] > 20); d, j = cKDTree(c["p"][q]).query(np.c_[t["x"], t["y"]][k]); e.append((c["v"][q[j]]-t["v"][k])[d <= 1])
    return np.median(np.concatenate(e))
T = {s: dict(np.load(D/f"m32_ast/ast{s}_stars.npz")) for s in (1, 2, 3, 4, 91)}
def run(cats, m, n, zp, S4, rad):
    r0 = cats[m, ""]["sv"]; th = np.sort(r0)[-min(n, len(r0))]; h, f, dv = [], [], []
    for s in S4:
        c, t = cats[m, s], T[s]; j = X.find(c, c["sv"] >= th, t, zp, rad); h.append(j >= 0); f.append(X.find(cats[m, ""], r0 >= th, t, zp, rad) >= 0); dv.append(np.where(j >= 0, c["v"][j]-zp-t["v"], np.nan))
    return np.concatenate(h), np.concatenate(f), np.concatenate(dv)
if __name__ == "__main__":
    cut, e, sm = map(float, sys.argv[1:4]); cats = build(cut, e, sm, ("", 1, 2, 3, 4, 91)); S4 = (1, 2, 3, 4); ms = ["avg4+rank", "avg4", "rival+rank", "rival", "cat", "mean"]; zp = {m: zeros(cats, m, S4) for m in ms}
    v = np.concatenate([T[s]["v"] for s in S4]); Q = (v >= 22.5) & (v < 24); com = lambda o, q: (o[0][q].mean()-o[1][q].mean())/(1-o[1][q].mean()); dif = lambda a, b, q: (100*(com(a, q)-com(b, q)), 100*((a[0]*1.-a[1])-(b[0]*1.-b[1]))[q].std()/q.sum()**.5)
    col = np.concatenate([T[s]["b"]-T[s]["v"] for s in S4]); ls = np.load(M.H/"overnight/sim/new/m32_starlist_v2.npy"); lc = ls[:, 0]-ls[:, 1]; WT = np.zeros(len(v)); cb = lambda c: np.clip(np.floor((c+.3)/.2), -1, 8).astype(int)
    for lo in (22.5, 23, 23.5):                                               # weight = share of the list's stars of that colour / share of the planted stars; list colours with no planted star go to the nearest colour that has some
        q = np.flatnonzero((v >= lo) & (v < lo+.5)); w = (ls[:, 1] >= lo) & (ls[:, 1] < lo+.5); k, n_k = np.unique(cb(col[q]), return_counts=True); near = k[abs(cb(lc[w])[:, None]-k[None]).argmin(1)]; share = {a: (near == a).mean()/(b/len(q)) for a, b in zip(k, n_k)}; WT[q] = [share[a] for a in cb(col[q])]
    for n in (30471, 48585):
        for rad in (1.5, 1):
            o = {m: run(cats, m, n, zp[m], S4, rad) for m in ms}; print(f"\nlist {n}, {rad} px: "+"  ".join(f"{m} {com(o[m], Q):.3f}" for m in ms))
            for a, b in (("avg4+rank", "avg4"), ("rival+rank", "rival"), ("avg4", "rival"), ("avg4+rank", "rival+rank"), ("cat", "rival"), ("cat", "mean"), ("mean", "rival")): print(f"   {a:10s} - {b:10s} "+"  ".join(f"{lab}: {x:+.1f}+-{y:.1f}" for lab, q in (("22.5-24", Q), ("22.5-23", Q & (v < 23)), ("23-23.5", (v >= 23) & (v < 23.5)), ("23.5-24", (v >= 23.5) & (v < 24)), ("24-24.5", (v >= 24) & (v < 24.5))) for x, y in [dif(o[a], o[b], q)]))
            if rad == 1.5:
                for a, b in (("avg4+rank", "avg4"), ("rival+rank", "rival"), ("cat", "mean")):      # by planted colour, and weighted to the new star list's colours (RULES.md, second amendment)
                    d = 100*((o[a][0]*1.-o[a][1])-(o[b][0]*1.-o[b][1])); w = WT[Q]; x = d[Q]; m = (w*x).sum()/w.sum()
                    print(f"   {a} - {b} by colour: "+"  ".join(f"{lab} {d[q].mean():+.1f}+-{d[q].std()/q.sum()**.5:.1f} (n{q.sum()})" for lab, q in (("bluer than 0.3", Q & (col < .3)), ("redder", Q & (col >= .3))))+f"  weighted to the real mix {m:+.1f}+-{((w*(x-m))**2).sum()**.5/w.sum():.1f}")
            if rad == 1.5: [print(f"   {m}: F555W error "+"  ".join(f"{lo}: {np.nanmedian(o[m][2][q]):+.3f}+-{A.mad(o[m][2][q][np.isfinite(o[m][2][q])]):.3f}" for lo in np.arange(21, 24, .5) for q in [(v >= lo) & (v < lo+.5)])) for m in ("cat", "avg4", "rival")]
    # validity 1: does the network trust planted stars more than real ones? Rival's peaks of the same F555W, matched in distance to the nearest other source brighter than 23.5. Judged at 22-22.5, where nearly every listed source is real
    def nnd(c): q = c["v"]-zp["rival"] < 23.5; d = cKDTree(c["p"][q]).query(c["p"], k=2)[0]; return np.where(d[:, 0] > .01, d[:, 0], d[:, 1])
    r = cats["rival", ""]; wr = cats["w rival", ""]["sv"]; dr = nnd(r)
    for lo in (22, 22.5, 23):
        a = np.flatnonzero((r["v"]-zp["rival"] >= lo) & (r["v"]-zp["rival"] < lo+.5)); b, db = [], []
        for s in S4: c = cats["rival", s]; j = X.find(c, np.ones(len(c["v"]), bool), T[s], zp["rival"], 1.); ok = j >= 0; m = c["v"][j]-zp["rival"]; ok &= (m >= lo) & (m < lo+.5); b.append(cats["w rival", s]["sv"][j[ok]]); db.append(nnd(c)[j[ok]])
        b, db = np.concatenate(b), np.concatenate(db); srt = a[np.argsort(dr[a])]; i = np.searchsorted(dr[srt], db).clip(2, len(srt)-3); mt = wr[srt[i[:, None]+np.arange(-2, 3)]].ravel()
        print(f"validity 1, F555W {lo}-{lo+.5}: median probability, real sources with like neighbours {np.median(mt):.3f}, planted stars {np.median(b):.3f} (n{len(b)}), difference {np.median(b)-np.median(mt):+.3f}; below 0.5: {np.mean(mt < .5):.3f} / {np.mean(b < .5):.3f}")
    # validity 2: oddly coloured stars, frame 91, by group; F555W light must be there (groups 0-3, 5, 6)
    t = T[91]; K = t["kind"]; vt = -2.5*np.log10(np.clip(t["f5"], 1e-9, None)/P["exptime"])+P["stmag_zp"]
    for m in ("rival+rank", "rival", "cat"):
        h, f, _ = run({k: q for k, q in cats.items()}, m, 30471, zp[m], (91,), 1.5) if not T[91].update(v=vt) else None; g = lambda k: np.isin(K, k); c = lambda q: (com((h, f), q), (h[q].std()/q.sum()**.5)); print(f"validity 2, {m}: found, same F555W light: ordinary colour {c(g([0]))[0]:.3f}+-{c(g([0]))[1]:.3f}  no F435W at all {c(g([1]))[0]:.3f}  0.4x {c(g([2]))[0]:.3f}  2x {c(g([3]))[0]:.3f}")
