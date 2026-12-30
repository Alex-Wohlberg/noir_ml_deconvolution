"""method.py fit SET | score SET      Method E, round 2. EVERY setting comes from settings.json; there are no others and no options.
SET = dev (frames 1-4) | rehearse (a renamed copy of frame 1, same code path as final) | final --final-look (frames 111-118, once).
fit    clean frame and the frames of SET -> work/fits/{s}.npz, stamped with the hash of settings, code and calibration files; frames already done with the same hash are kept
score  the network's own list (present small networks, mean image) against Method E, with overnight/retrain/score_retrain.py's own functions (nearest entry within 1.5 px and 1 mag, chance matches of the
       clean frame removed, equal list length on the clean frame, jackknife over 64 cells of 256 px). Writes work/score_SET.txt too."""
import sys; sys.dont_write_bytecode = True; ROOT = "/home/alex/noir_ml/mycode"; sys.path[:0] = [ROOT+"/overnight/hybrid", ROOT+"/overnight/sim", ROOT+"/overnight/2026-12-29_night/evidence2"]
import hashlib, json, os, time; from pathlib import Path; os.environ["OMP_NUM_THREADS"] = "1"; os.chdir(ROOT); import numpy as np, hybrid as H, evidence as V; from multiprocessing import get_context; from scipy.spatial import cKDTree
HERE = Path(V.__file__).resolve().parent; SET = json.loads((HERE/"settings.json").read_text()); S = H.S; SC = np.array([S.MT[b]["normalization"]["scale_a"] for b in (S.B, S.V)]); FITS = HERE/"work/fits"; LISTS = SET["lists"]
STAMP = hashlib.sha256(b"".join([json.dumps(SET["fit"], sort_keys=True).encode()]+[(HERE/f).read_bytes() for f in ("evidence.py", "stamps.c", SET["fit"]["psf"], SET["fit"]["reg"])])).hexdigest()
def path(t, s, b=""): return Path(t.format(s=s, b=b, **SET["folders"]))
def which(s):
    """the set of a frame; the held-out one opens only with --final-look"""
    for n, z in SET["sets"].items():
        if s in z["frames"]: assert n != "final" or "--final-look" in sys.argv, "frames 111-118 are held out"; return z
    raise AssertionError(f"frame {s} is in no set")
def netmap(s): f = np.mean([np.load(path(t, s)) for t in (SET["clean"] if s == 0 else which(s))["nets"]], 0).astype(float); return np.stack([H.desky(f[b]) for b in (0, 1)])
S.mosaic = lambda arm, s, b: netmap(s)[(S.B, S.V).index(b)]
def observed(s):
    """network units. F435W has no data in its first two columns: they get the third column's values"""
    from simlib import A, MED, TGT, FILES, BANDS, rd; o = np.stack([A[b]*(rd(FILES[b][0] if s == 0 else path(which(s)["observed"], s, b))-MED[b])+TGT[b] for b in BANDS]); o[0][:, :2] = o[0][:, 2:3]; return o
def pool(parts):
    with get_context("fork").Pool(SET["processes"]) as p: return p.map(V._part, parts, chunksize=1)
def fit(s):
    f = FITS/f"{s}.npz"; FITS.mkdir(parents=True, exist_ok=True)
    if f.exists() and str(np.load(f)["stamp"]) == STAMP: print("frame", s, "already done", flush=True); return
    t = time.time(); c = V.catalogue(observed(s), netmap(s)*SC[:, None, None], SET["fit"], pool=pool); np.savez(str(f)+".tmp.npz", stamp=STAMP, **c); os.replace(str(f)+".tmp.npz", f); print(f"frame {s}: {time.time()-t:.0f} s, stars {len(c['x'])}, added {c['added'].sum()}, median chi2 per pixel {np.median(c['chi']):.2f}", flush=True)
mag = lambda q, x: -2.5*np.log10(np.clip(q, 1e-9, None)/S.MT[x]["photometry"]["exptime"])+S.MT[x]["photometry"]["stmag_zp"]
def base(s): b = S.catalogue("net", s); b["added"] = np.zeros(len(b["v"]), bool); b["E"] = np.zeros(len(b["v"])); return b
def merge(b, s, q=None, p=None, keep=None, src=None):
    """network list as it is + added stars. Rank in filter b: q x S/N x u^p, u = error of an isolated star's light / error of this star's light (its neighbours and the other filter free), at most 1"""
    q, p = SET["rank"]["q"] if q is None else q, SET["rank"]["p"] if p is None else p; c = np.load(src or FITS/f"{s}.npz"); assert src or str(c["stamp"]) == STAMP, "fit made with other settings"
    k = c["added"]; P = np.c_[c["x"], c["y"]][k]; i = np.rint(P).astype(int).clip(0, S.W-1); e = S.EDGE[i[:, 1], i[:, 0]]; P, i, f, sig, E = P[e], i[e], c["f"][k][e], c["sig"][k][e] if "sig" in c else np.ones((e.sum(), 2)), c["E"][k][e]
    t = np.array([S.TILE[a, d] for a, d in zip(i[:, 1]//128, i[:, 0]//128)]); u = np.minimum(1, V.alone(SET["fit"])/np.maximum(sig, 1e-9)); r = q*f/np.c_[S.NO[S.B][t], S.NO[S.V][t]]*u**p
    a = dict(p=P, v=mag(f[:, 1]/SC[1], S.V), b=mag(f[:, 0]/SC[0], S.B), sv=r[:, 1], sb=r[:, 0], added=np.ones(len(P), bool), E=E); g = np.ones(len(P), bool) if keep is None else keep(b, a); return {z: np.concatenate([b[z], a[z][g]]) for z in b}
def ridge(b, a): m = b["sv"] > 5; return abs(a["b"]-a["v"]-np.median((b["b"]-b["v"])[m])) < 1          # report only: additions within 1 mag of the network list's median colour
class Data:
    def __init__(s, name):
        s.FR = tuple(SET["sets"][name]["frames"]); s.T = {f: dict(np.load(path(which(f)["stars"], f))) for f in s.FR}; al = lambda k: np.concatenate([s.T[f][k] for f in s.FR]); s.v = al("v"); s.xy = np.c_[al("x"), al("y")]; s.fr = np.concatenate([np.full(len(s.T[f]["v"]), f) for f in s.FR]); s.cell = (s.xy[:, 1]//256).astype(int)*8+(s.xy[:, 0]//256).astype(int)
        s.base = {f: base(f) for f in (0, *s.FR)}; s.zp = S.zeros({("n", f): c for f, c in s.base.items()}, "n", s.FR, s.T); s.P = (s.v >= 22.5) & (s.v < 24); n = SET["neighbour"]; c = s.base[0]; q = c["sv"] >= n["least_sn"]; m0 = c["v"][q]-s.zp["v"]
        s.close = np.array([any(m0[l] < v+n["at_most_mag_fainter"] for l in L) for L, v in zip(cKDTree(c["p"][q]).query_ball_point(s.xy, n["within_px"]), s.v)]) & s.P; s.b = s.score(s.base)
    def score(s, C): C = {("n", f): c for f, c in C.items()}; return {n: S.score(C, "n", s.FR, s.T, s.zp, how, N) for n, (how, N) in LISTS.items()}
    def gain(s, o, n, m): return S.jack(lambda q: S.comp(o[n], m & q)-S.comp(s.b[n], m & q), s.cell)
    def excess(s, C, n):
        """Entries that are probably not stars, critic's first method: share of additions in the real clean list minus their share among recovered planted stars (real sources claim their own entry first), by half magnitude, 21-24.5"""
        how, N = LISTS[n]; rk = lambda c: c["sv"] if how == "v" else np.minimum(c["sv"], c["sb"]); zp = s.zp["v"]; th = np.sort(rk(C[0]))[-N]; k0 = rk(C[0]) >= th; ad, vm = [], []
        for f in s.FR:
            c = C[f]; k = np.flatnonzero(rk(c) >= th); t = s.T[f]; Q = np.r_[np.c_[t["x"], t["y"]], C[0]["p"][k0]]; M = np.r_[t["v"], C[0]["v"][k0]-zp]; L = cKDTree(c["p"][k]).query_ball_point(Q, 1.5); I = np.repeat(np.arange(len(Q)), [len(l) for l in L]); J = k[np.concatenate([np.array(l, int) for l in L]).astype(int)]; ok = abs(c["v"][J]-zp-M[I]) < 1; I, J = I[ok], J[ok]; used, done = np.zeros(len(c["v"]), bool), np.zeros(len(Q), bool)
            for z in np.argsort(np.hypot(*(c["p"][J]-Q[I]).T)):
                if not done[I[z]] and not used[J[z]]:
                    done[I[z]] = used[J[z]] = True
                    if I[z] < len(t["v"]): ad.append(c["added"][J[z]]); vm.append(c["v"][J[z]]-zp)
        ad, vm = np.array(ad), np.array(vm); v0 = C[0]["v"]-zp; ex = er = 0
        for l in np.arange(21, 24.5, .5):
            a, q = k0 & (v0 >= l) & (v0 < l+.5), (vm >= l) & (vm < l+.5)
            if a.sum() and q.sum(): pp = ad[q].mean(); ex += (C[0]["added"][a].mean()-pp)*a.sum(); er += pp*(1-pp)/q.sum()*a.sum()**2
        return ex, er**.5, int(C[0]["added"][k0].sum())
    def report(s, nm, C, out=print):
        o = s.score(C); f = lambda z: "%+.1f+-%.1f" % z; v = s.v; far = s.P & ~s.close; W = {"22.5-24": s.P, "with neighbour": s.close, "without": far, "21-25": (v >= 21) & (v < 25), "24-25": (v >= 24) & (v < 25)}; out(nm)
        for n in LISTS: e = s.excess(C, n); out(f"  {n:14s} {S.comp(s.b[n], s.P):.1f} -> {S.comp(o[n], s.P):.1f} | "+" | ".join(f"{k} {f(s.gain(o, n, m))}" for k, m in W.items())+" | by frame "+" ".join(f"{S.comp(o[n], s.P & (s.fr == q))-S.comp(s.b[n], s.P & (s.fr == q)):+.1f}" for q in s.FR)+f" | additions {e[2]}, probably not stars {e[0]:.0f}+-{e[1]:.0f} ({100*e[0]/max(e[2], 1):.0f}%)")
        return o
def verdict(d, o, out):
    a, b = "F555W 7 sigma", "F555W 5 sigma"; g = {n: d.gain(o, n, d.P) for n in LISTS}; full = d.gain(o, b, (d.v >= 21) & (d.v < 25)); c = d.gain(o, b, d.close); win = lambda x, y: g[x][0] >= 1.5 and g[x][0] > 2*g[x][1] and g[y][0] >= -.5
    out(f"21-25 on the 5 sigma F555W list does not lose: {full[0] >= 0}\nGoal D: {(win(a, b) or win(b, a)) and full[0] >= 0}\nGoal C: {c[0] >= 3 and c[0] > 2*c[1] and min(g[a][0], g[b][0]) >= -.5 and full[0] >= 0}\nusable for the CMD (no both-filter list below -0.5): {min(g[n][0] for n in LISTS if n.startswith('both')) >= -.5}")
if __name__ == "__main__":
    job, name = sys.argv[1:3]; FR = SET["sets"][name]["frames"]; [which(s) for s in FR]
    if job == "fit": [fit(s) for s in (0, *FR)]
    else:
        L = []; out = lambda t: (L.append(t), print(t, flush=True)); d = Data(name); out(f"{name}: settings and code {STAMP[:12]}; planted stars 22.5-24 {d.P.sum()}, with a neighbour {d.close.sum()}"); o = d.report(f"Method E, rank {SET['rank']}, minus the network's own list", {s: merge(d.base[s], s) for s in (0, *FR)}, out); verdict(d, o, out); (HERE/f"work/score_{name}.txt").write_text("\n".join(L)+"\n")
