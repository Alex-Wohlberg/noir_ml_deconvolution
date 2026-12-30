"""
catlib.py  -  images, detection, measurement and scoring for the catalogue avenue.

Development uses test frames 1 and 2 only: loading 3 or 4 fails unless FINAL=1.
Everything is in counts of the OBSERVED frame (flux of a planted star = its fv / fb).
"""
import json, os, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, uniform_filter
from scipy.spatial import cKDTree
MY = Path("/home/alex/noir_ml/mycode"); HERE = MY/"overnight/catalogue"; sys.dont_write_bytecode = True; sys.path.insert(0, str(MY)); _cwd = os.getcwd(); os.chdir(MY)
import ast_score as A
from cmd_two_band import PSF
from red_pnp_deconvolve import load_kernel
from rl_rival import D, FILES, rd, recipe_psf
from astropy.io import fits
os.chdir(_cwd)
FINAL = os.environ.get("FINAL") == "1"; DEV = (1, 2); TEST = (3, 4)
B, V = "f435w", "f555w"; BANDS = (B, V); CACHE = Path(os.environ.get("CAT_CACHE", HERE/"cache"))
META = {b: json.loads((D/f"m32_fullj_sc_{b}/meta.json").read_text()) for b in BANDS}
ZP = {b: META[b]["photometry"]["stmag_zp"]+2.5*np.log10(META[b]["photometry"]["exptime"]) for b in BANDS}   # mag = ZP-2.5 log10(counts)
C = np.array(META[V]["corners"]); SA = {b: META[b]["normalization"]["scale_a"] for b in BANDS}
RUNS = ("", "_s10", "_s11", "_s12"); mad = A.mad
def guard(s):
    if s and int(s) in TEST and not FINAL: raise SystemExit("frames 3 and 4 are locked until the final test")
def stitch(t):
    o = np.zeros((2048, 2048), np.float32)
    for (i, j), q in zip(C, t): o[i:i+128, j:j+128] = q
    return o
def tiles(im): return np.stack([im[i:i+128, j:j+128] for i, j in C])
def recon(m, s, b, run=None):
    """Raw reconstruction (its own sky still in). m: rival, avg4, r0..r3 (single cross runs), solo."""
    guard(s)
    if m == "rival": return np.load(MY/f"rl_out/{'ast'+str(s) if s else 'rl'}_{b}.npy").astype(np.float32)
    if m == "avg4": return np.mean([recon(f"r{k}", s, b) for k in range(4)], 0)
    if m == "old4": return np.mean([stitch(np.load(A.R/f"cmd_bands_full_joint_sc{'_ast'+str(s) if s else ''}{r}"/b/"val_recon.npy").reshape(-1, 128, 128)/SA[b]) for r in RUNS], 0)
    base = "cmd_xb_solo" if m == "solo" else "cmd_xb_cross"; run = "" if m == "solo" else RUNS[int(m[1])]
    return stitch(np.load(A.R/f"{base}{'_ast'+str(s) if s else ''}{run}"/b/"val_recon.npy").reshape(-1, 128, 128)/SA[b])
def nosky(im):
    t = tiles(im); sk = np.array([A.sky_stats(q)[0] for q in t]); return stitch(t-sk[:, None, None])
def image(m, s, b):
    if isinstance(m, tuple): return sum(w*image(k, s, b) for k, w in m)     # weighted mixture of images, e.g. (("avg4", .8), ("solo", .2))
    f = CACHE/f"im_{m}_{s or 0}_{b}.npy"
    if not f.exists(): np.save(f, nosky(recon(m, s, b)).astype(np.float32))
    guard(s); return np.load(f)
def observed(s, b):
    guard(s); return rd(FILES[b][0]) if not s else fits.getdata(D/f"m32_ast/ast{s}_{b}.fits").astype(float)
def kernel(m, b):
    p = recipe_psf(b) if m == "rival" else np.asarray(load_kernel(str(MY/PSF[b])), float); return p/p.sum()
def otf(p, n=2048):
    k = np.zeros((n, n)); h, w = p.shape
    cy, cx = np.unravel_index(p.argmax(), p.shape); k[:h, :w] = p; return np.fft.rfft2(np.roll(k, (-cy, -cx), (0, 1)))
def noise():
    f = CACHE/"noise.npz"
    if not f.exists():
        cwd = os.getcwd(); os.chdir(MY); n = A.noise(); os.chdir(cwd); np.savez(f, **{b: n[b]/SA[b] for b in BANDS})
    z = np.load(f); return {b: z[b] for b in BANDS}           # flux error of an isolated star, counts, per tile
def tile_of(y, x): return (y.astype(int)//128)*16+x.astype(int)//128
assert all(tuple(C[k]) == (128*(k//16), 128*(k%16)) for k in range(256))
_e = np.arange(2048) % 128; INNER = ((_e >= 4) & (_e < 124))[:, None] & ((_e >= 4) & (_e < 124))[None]
def tmax(im):      # local maxima inside each tile, as ast_score does
    t = tiles(im); return stitch((t >= maximum_filter(t, (0, 3, 3))) & (t > 0)).astype(bool) & INNER
def tfilt(f, im): return stitch(np.stack([f(q) for q in tiles(im)]))
def box(im): return stitch(9*uniform_filter(tiles(im).astype(np.float64), (0, 3, 3)))
def baseline(m, s):
    """The catalogue exactly as ast_score.py makes it."""
    v, b = image(m, s, V), image(m, s, B); y, x = np.nonzero(tmax(v)); t = tile_of(y, x); n = noise(); fv, fb = box(v)[y, x], box(b)[y, x]
    return make(x, y, fv, fb, fv/n[V][t], fb/n[B][t])
def make(x, y, fv, fb, sv, sb, **k):
    mg = lambda f, b: ZP[b]-2.5*np.log10(np.clip(f, 1e-9, None)); return dict(p=np.c_[x, y].astype(float), v=mg(fv, V), b=mg(fb, B), fv=fv, fb=fb, sv=sv, sb=sb, **k)
def stars(s): guard(s); return dict(np.load(D/f"m32_ast/ast{s}_stars.npz"))
RANK = {"V": lambda c: c["sv"], "both": lambda c: np.minimum(c["sv"], c["sb"])}
SIZES = {"V": (18102, 30471, 48585), "both": (11796, 17527, 26542)}       # the rival at 10, 7, 5 sigma
def zeros(cats, S):
    e = {"v": [], "b": []}
    for s in S:
        c, t = cats[s], stars(s); q = np.flatnonzero(c["sv"] > 10); g = t["v"] < 22; d, j = cKDTree(c["p"][q]).query(np.c_[t["x"], t["y"]][g])
        for k in e: e[k].append((c[k][q[j]]-t[k][g])[d <= 1])
    return {k: np.nanmedian(np.concatenate(e[k])) for k in e}
def find(c, k, t, zp, rad, dm=1.):
    q = np.flatnonzero(k); d, j = cKDTree(c["p"][q]).query(np.c_[t["x"], t["y"]]); j = q[j]; return np.where((d <= rad) & (abs(c["v"][j]-zp-t["v"]) < dm), j, -1)
def score(cats, S, name, n, rad, zp=None, rk=None):
    """cats: {0: clean, s: ...}. Per planted star: hit, floor, colour error, F555W error."""
    rk = rk or RANK[name]; zp = zp or zeros(cats, S); r0 = rk(cats[0]); th = np.sort(r0)[-n]; o = [[] for _ in range(4)]
    for s in S:
        c, t = cats[s], stars(s); j = find(c, rk(c) >= th, t, zp["v"], rad); f = find(cats[0], r0 >= th, t, zp["v"], rad) >= 0; h = j >= 0
        ok = h & (c["fb"][j] > 0); ce = np.where(ok, c["b"][j]-c["v"][j]-zp["b"]+zp["v"]-t["b"]+t["v"], np.nan); ve = np.where(h, c["v"][j]-zp["v"]-t["v"], np.nan)
        for a, b in zip(o, (h, f, ce, ve)): a.append(b)
    return [np.concatenate(x) for x in o]
def truth(S): return {k: np.concatenate([stars(s)[k] for s in S]) for k in ("x", "y", "v", "b", "fv", "fb")}
comp = lambda o, P: (o[0][P].mean()-o[1][P].mean())/(1-o[1][P].mean())
def diff(a, b, P): d = ((a[0]*1.-a[1])-(b[0]*1.-b[1]))[P]; return 100*(comp(a, P)-comp(b, P)), 100*d.std()/P.sum()**.5
def slope(o, T, g): return np.polyfit((T["b"]-T["v"])[g], np.clip(o[2][g], -1, 1), 1)[0]
def report(sets, S, refs=("rival", "avg4"), sizes=(1, 2), rads=(1., 1.5), names=("V", "both"), colour=False):
    """sets: {method: {0: cat, s: cat}}; prints method minus each reference, in points."""
    T = truth(S); v = T["v"]; R = {"22.5-24": (22.5, 24), "23-23.5": (23, 23.5), "23.5-24": (23.5, 24), "21-22.5": (21, 22.5)}; out = {}
    for name in names:
        for i in sizes:
            n = SIZES[name][i]
            for rad in rads:
                o = {m: score(c, S, name, n, rad) for m, c in sets.items()}; print(f"\n{name} N={n} {rad}px")
                for m in sets:
                    P = (v >= 22.5) & (v < 24); print(f"  {m:18s} C {100*comp(o[m], P):5.1f} | "+" | ".join(f"-{r}: "+"  ".join("%s %+5.1f+-%.1f" % (k, *diff(o[m], o[r], (v >= a) & (v < b))) for k, (a, b) in R.items()) for r in refs if r != m and r in o))
                    out[name, i, rad, m] = {r: diff(o[m], o[r], P) for r in refs if r in o}
                if colour and rad == 1:
                    ok = np.all([np.isfinite(o[m][2]) for m in sets], 0)
                    for m in sets: print(f"  {m:18s} colour scatter(bias) on common stars "+"  ".join(f"{lo}: {mad(o[m][2][g]):.3f}({np.median(o[m][2][g]):+.3f})" for lo in np.arange(21, 24, .5) for g in [ok & (v >= lo) & (v < lo+.5)] if g.sum() > 20)+f"  pull 21-22.5 {slope(o[m], T, ok & (v < 22.5)):+.3f} 22.5-24 {slope(o[m], T, ok & (v >= 22.5) & (v < 24)):+.3f}  F555W scatter "+" ".join(f"{mad(o[m][3][g]):.3f}" for lo in np.arange(22, 24, .5) for g in [ok & (v >= lo) & (v < lo+.5)] if g.sum() > 20))
    return out
