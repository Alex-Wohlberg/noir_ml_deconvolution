"""realscore.py: Method E on the real planted frames 1-4, with the frozen scorer's own functions (overnight/retrain/score_retrain.py).
   realscore.py fit TAG "dict(...)" [S...]   catalogues of the clean frame (0) and frames S (default 1 2 3 4) -> work/real_TAG_S.npz
   realscore.py score TAG...  (FRAMES="1 2" limits the frames)                 baseline and Method E, list lengths 30,471 and 48,585"""
import sys, time; sys.dont_write_bytecode = True; sys.path[:0] = ["/home/alex/noir_ml/mycode/overnight/hybrid", "/home/alex/noir_ml/mycode/overnight/sim"]
import os; from pathlib import Path; os.chdir(Path(__file__).resolve().parents[3]); import numpy as np, hybrid as H; from multiprocessing import get_context; from scipy.spatial import cKDTree
S = H.S; W = Path(__file__).resolve().parent/"work"; OK = (0, 1, 2, 3, 4); N0 = H.SM.parents[1]/"2026-12-28_night/small"; SC = [S.MT[b]["normalization"]["scale_a"] for b in (S.B, S.V)]; FR = tuple(int(q) for q in os.environ.get("FRAMES", "1 2 3 4").split())
OLD = Path(__file__).resolve().parents[1]/"evidence/work"                          # network images of frames 1-4, made there by infer_real.py
HELD = os.environ.get("FINAL_LOOK") == "yes"                                       # frames 111-118 are held out: they open only for the single final look
def guard(s): assert s in OK or (HELD and 111 <= s <= 118), f"frame {s} is not a development frame"
def folder(s): guard(s); return H.SM.parents[1]/"2026-12-28_night/frames" if s > 110 else S.D/"m32_ast"
def raw(s): guard(s); return np.mean([np.load(p) for p in ((N0/f"sm_new_1_{s}.npy", N0/f"sm_base_2_{s}.npy") if s > 110 else (H.SM/f"sm_new_1_{s}.npy", N0/"sm_base_2_0.npy" if s == 0 else OLD/f"sm_base_2_{s}.npy"))], 0).astype(float)
def netmap(s): f = raw(s); return np.stack([H.desky(f[b]) for b in (0, 1)])                                            # raw counts, F435W, F555W
S.mosaic = lambda arm, s, b: netmap(s)[(S.B, S.V).index(b)]
def observed(s):
    """network units. F435W has no data in its first two columns (one repeated number): they get the third column's values, so that no edge is seen there."""
    guard(s); from simlib import A, MED, TGT, FILES, BANDS, rd; o = np.stack([A[b]*(rd(FILES[b][0] if s == 0 else folder(s)/f"ast{s}_{b}.fits")-MED[b])+TGT[b] for b in BANDS]); o[0][:, :2] = o[0][:, 2:3]; return o
def fit(tag, o, frames):
    import evidence as V
    for s in frames:
        t = time.time(); net = netmap(s)*np.array(SC)[:, None, None]
        def pool(parts):
            with get_context("fork").Pool(2) as p: return p.map(V._part, parts, chunksize=1)
        c = V.catalogue(observed(s), net, o, pool=pool); np.savez(W/f"real_{tag}_{s}.npz", **c); print(tag, o, "frame", s, f"{time.time()-t:.0f} s, stars {len(c['x'])}, added {c['added'].sum()}, median chi2 per pixel {np.median(c['chi']):.2f}", flush=True)
def cat(tag, s, how=("light", 1., 3.), base={}):
    """The frozen catalogue of the network image, plus the added stars in the same quantities. how: rank of the added stars (light, E or their
    geometric mean geo; all in sigma), factor, least evidence [, move: network peaks at their fitted places] [, drop: network peaks with less evidence of their own go]."""
    if s not in base: base[s] = S.catalogue("net", s)
    b = {k: v.copy() for k, v in base[s].items()}; b["added"] = np.zeros(len(b["v"]), bool)
    if tag is None: return b
    c = np.load(W/f"real_{tag}_{s}.npz"); move, drop = (*how[3:], 0, 0)[:2]
    if move or drop:
        n = ~c["added"]; d, j = cKDTree(b["p"]).query(c["start"][n]); hit = d < 1e-3; j = j[hit]                         # frozen entry of every fitted network star (the frozen list leaves out the tile borders)
        if move: b["p"][j] = np.c_[c["x"], c["y"]][n][hit]
        if drop: g = np.ones(len(b["v"]), bool); g[j[c["E"][n][hit] < drop]] = False; b = {q: z[g] for q, z in b.items()}
    k = c["added"] & (c["E"] > how[2]); p = np.c_[c["x"], c["y"]][k]; f = c["f"][k]/SC; i = np.rint(p).astype(int).clip(0, S.W-1); e = S.EDGE[i[:, 1], i[:, 0]]; p, f, i, E = p[e], f[e], i[e], c["E"][k][e]; t = np.array([S.TILE[a, q] for a, q in zip(i[:, 1]//128, i[:, 0]//128)])
    mag = lambda q, x: -2.5*np.log10(np.clip(q, 1e-9, None)/S.MT[x]["photometry"]["exptime"])+S.MT[x]["photometry"]["stmag_zp"]; sn = [f[:, q]*SC[q]/S.NO[x][t] for q, x in ((0, S.B), (1, S.V))]; r = {"light": 1., "E": E/np.maximum(sn[1], .1), "geo": np.sqrt(E/np.maximum(sn[1], .1))}[how[0]]*how[1]
    a = dict(p=p, v=mag(f[:, 1], S.V), b=mag(f[:, 0], S.B), sv=sn[1]*r, sb=sn[0]*r, added=np.ones(len(p), bool)); return {q: np.concatenate([b[q], a[q]]) for q in b}
class Real:
    def __init__(s):
        s.T = {f: dict(np.load(folder(f)/f"ast{f}_stars.npz")) for f in FR}; al = lambda k: np.concatenate([s.T[f][k] for f in FR]); s.v = al("v"); s.cell = (al("y")//256).astype(int)*8+(al("x")//256).astype(int); s.P = (s.v >= 22.5) & (s.v < 24); s.base = {f: cat(None, f) for f in (0, *FR)}; s.zp = S.zeros({("n", f): c for f, c in s.base.items()}, "n", FR, s.T)
        c0 = s.base[0]; q = c0["sv"] > 0; tr = cKDTree(c0["p"][q]); m0 = c0["v"][q]-s.zp["v"]; close = []                 # a real source of similar or greater light (up to 0.75 mag fainter) within 3 px on the clean frame
        for f in FR: close += [any(m0[l] < v+.75 for l in L) for L, v in zip(tr.query_ball_point(np.c_[s.T[f]["x"], s.T[f]["y"]], 3), s.T[f]["v"])]
        s.close = np.array(close) & s.P; s.o = {n: S.score({("n", f): c for f, c in s.base.items()}, "n", FR, s.T, s.zp, "v", N) for n, N in LEN.items()}
    def baseline(s): return " | ".join(f"{n}: {S.comp(o, s.P):.1f} close {S.comp(o, s.close):.1f}" for n, o in s.o.items())
    def line(s, tag, how=("light", 1., 3.), full=False):
        C = {("n", f): cat(tag, f, how) for f in (0, *FR)}; t = []
        for n, N in LEN.items():
            o = S.score(C, "n", FR, s.T, s.zp, "v", N); D = lambda m: "%+.1f+-%.1f" % S.jack(lambda q: S.comp(o, m & q)-S.comp(s.o[n], m & q), s.cell); th = np.sort(C["n", 0]["sv"])[-N]; k = C["n", 0]["sv"] >= th; t.append(f"{n}: {S.comp(o, s.P):.1f} gain {D(s.P)} close {S.comp(o, s.close):.1f} gain {D(s.close)} added in list {int(C['n', 0]['added'][k].sum())}")
            if full: t[-1] += " | half mags 21..24.5 "+" ".join(D((s.v >= l) & (s.v < l+.5)) for l in np.arange(21, 24.5, .5))
        return " | ".join(t)
PSFMOD = ((.068, .047, .020, .025), (.007, .039, 0., 0.))        # psfcheck.py: 827 isolated bright stars of the clean frame
HOWS = (("light", 1., 3.), ("light", 1., 4.), ("light", .7, 3.), ("light", .5, 3.), ("geo", 1., 3.), ("E", 1., 3.))
LEN = {"7s": 30471, "5s": 48585}
if __name__ == "__main__":
    if sys.argv[1] == "fit": fit(sys.argv[2], eval(sys.argv[3]), [int(x) for x in sys.argv[4:]] or list(OK))
    else:
        R = Real(); print("planted 22.5-24:", R.P.sum(), "with a real neighbour within 3 px:", R.close.sum(), "\nbaseline (network list)", R.baseline(), flush=True)
        for t in sys.argv[2:]:
            for how in eval(os.environ.get("HOW", "HOWS")): print(t, how, R.line(t, how, "FULL" in os.environ), flush=True)
