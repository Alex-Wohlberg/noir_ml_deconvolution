"""
pilot_score.py - how much light does a method put in one filter because of what it saw in the OTHER filter?

For every planted star, light = (result with the planted stars) - (result on the clean frame) in a 5x5 box. No detection
is needed, so nothing is hidden by a selection. Within a half-magnitude bin, in units of a typical star's light,
    recovered = a * (light the star really has in this filter) + c
a is the share of real light returned and c is light that is there however faint the star really is in this filter:
the GUESSED part. An honest method has c = 0. pull = c/(a+c): 0 = measured, 1 = pure guess.

  natural  the 4 ordinary test frames (colours vary as in real stars; works today)
  pilot    frame 91 (stars with odd colours, single-filter stars, bright stars between pixels)
  selftest leak a known 30% of a typical star into the rival's F435W and check that c = 0.30 comes back

Usage (from mycode/): PYTHONPATH=.:overnight/pilot python overnight/pilot/pilot_score.py natural|pilot|selftest [arm ...]
"""
import os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter, maximum_filter
import ast_score as A, ast_diagnose as G
from rl_rival import D
from pilot_make import ctyp, KS
P = "overnight/pilot"; S4 = ("", "_s10", "_s11", "_s12")
ARMS = {"cross": ("cmd_xb_cross", ("",)), "avg4": ("cmd_xb_cross", S4), "solo": ("cmd_xb_solo", ("",)), "old": ("cmd_bands_full_joint_sc", ("",)), "wrong": ("cmd_xb_wrong", ("",)), "rival": None}
EXP = 1279.
def tiles(arm, s, b):
    """Sky-subtracted tiles in counts. Frame 91 is stored as ..._ast91_s0 (random seed 0, the same as the clean run)."""
    if arm != "rival":
        G.BASE, G.RUNS = str(A.R/ARMS[arm][0]), [r or "_s0" for r in ARMS[arm][1]] if s == 91 else list(ARMS[arm][1]); return G.tiles("ours", s, b)
    if s != 91: return G.tiles("rival", s, b)
    _, C, a, ph = G.tiles("rival", "", b); f = np.load(f"{P}/rl_ast91_{b}.npy").astype(float); im = np.stack([f[i:i+128, j:j+128] for i, j in C]); return im-np.array([A.sky_stats(t)[0] for t in im])[:, None, None], C, a, ph
CACHE = Path(os.environ.get("PILOT_CACHE", "/tmp/pilot_cache"))
def clean(arm, b):
    """Clean-frame tiles, computed once per arm and filter."""
    f = CACHE/f"clean_{arm}_{b}.npy"
    if not f.exists(): CACHE.mkdir(exist_ok=True, parents=True); g = f.with_suffix(f".{os.getpid()}.npy"); np.save(g, tiles(arm, "", b)[0].astype(np.float32)); g.replace(f)
    return np.load(f).astype(float)
def light(j):
    """Added light at each planted star, box of n px, plus whether a peak of >= half a typical star is there with / without it."""
    arm, s, b, n = j; T = dict(np.load(D/f"m32_ast/ast{s}_stars.npz")); on, C, _, ph = tiles(arm, s, b); off = clean(arm, b)
    k = {tuple(c): i for i, c in enumerate(C.tolist())}; y, x = np.rint(T["y"]).astype(int), np.rint(T["x"]).astype(int); i = np.array([k[(p//128*128, q//128*128)] for p, q in zip(y, x)]); u, v = y % 128, x % 128
    box = lambda im, m: (m*m*uniform_filter(im, (0, m, m)))[i, u, v]; pk = lambda im: maximum_filter(np.where(im >= maximum_filter(im, (0, 3, 3)), 9*uniform_filter(im, (0, 3, 3)), 0), (0, 3, 3))[i, u, v]
    return box(on, n)-box(off, n), pk(on), pk(off), ph
def tmean(a, cut=.05): a = np.sort(a); k = int(cut*len(a)); return a[k:len(a)-k].mean()
def fit(y, k, rng=None, nb=300):
    """Robust line y = a k + c (Huber-like reweighting); bootstrap errors."""
    def one(y, k):
        X = np.c_[k, np.ones(len(k))]; w = np.ones(len(k))
        for _ in range(8): q = np.linalg.lstsq(X*w[:, None], y*w, rcond=None)[0]; r = y-X@q; s = 1.4826*np.median(abs(r))+1e-9; w = np.sqrt(np.minimum(1, 2.5*s/np.maximum(abs(r), 1e-9)))
        return q
    q = one(y, k); rng = rng or np.random.default_rng(0); B = np.array([one(y[i], k[i]) for i in rng.integers(0, len(k), (nb, len(k)))]); pull = lambda q: q[..., 1]/(q[..., 0]+q[..., 1])
    return q, B.std(0), pull(q), pull(B).std()
def typical(T, ph):
    """Typical light in each filter given the light in the other one."""
    f = lambda m, b: ph[b]["exptime"]*10**(-.4*(m-ph[b]["stmag_zp"])); g = np.arange(21, 26, .05); gb = g+ctyp(g); o = np.argsort(gb)
    return f(T["v"]+ctyp(T["v"]), "f435w"), f(np.interp(T["b"], gb[o], g[o]), "f555w"), np.interp(T["b"], gb[o], g[o])
if __name__ == "__main__":
    mode = sys.argv[1]; arms = sys.argv[2:] or (["rival"] if mode != "natural" else ["cross", "avg4", "solo", "old", "rival"]); SS = (91,) if mode != "natural" else (1, 2, 3, 4); n = 5
    J = [(a, s, b, n) for a in arms for s in SS for b in A.BANDS]
    with ProcessPoolExecutor(3) as ex: R = dict(zip([j[:3] for j in J], ex.map(light, J)))
    ph = {b: R[arms[0], SS[0], b][3] for b in A.BANDS}; T = {s: dict(np.load(D/f"m32_ast/ast{s}_stars.npz")) for s in SS}; cat = lambda f: np.concatenate([f(s) for s in SS])
    if mode == "natural":
        ty = {s: typical(T[s], ph) for s in SS}; v = cat(lambda s: T[s]["v"]); V = {"f435w": v, "f555w": cat(lambda s: ty[s][2])}; tl = {"f435w": cat(lambda s: ty[s][0]), "f555w": cat(lambda s: ty[s][1])}; tr = {"f435w": cat(lambda s: T[s]["fb"]), "f555w": cat(lambda s: T[s]["fv"])}
        print("Natural colours, 4 test frames. pull = guessed share of the light in that filter (0 = measured, 1 = guessed)")
        for b in A.BANDS:
            for lo in (22, 22.5, 23, 23.5, 24):
                g = (V[b] >= lo) & (V[b] < lo+.5); k = tr[b][g]/tl[b][g]; line = f"  {b} F555W-equivalent {lo}-{lo+.5} n{g.sum():4d} (true light 10/90%: {np.percentile(k, 10):.2f}-{np.percentile(k, 90):.2f} of typical)"
                for a in arms: q, e, p, pe = fit(cat(lambda s: R[a, s, b][0])[g]/tl[b][g], k); line += f"  {a}: pull {p:+.2f}+-{pe:.2f} total {q.sum():.2f}"
                print(line)
        sys.exit()
    t = T[91]; K = t["kind"]; br = K == 7
    for a in arms:
        print(f"\n===== {a}: stars with odd colours, planted reference F555W 22.5-24")
        for b, ks, kk, ty in (("f435w", (0, 1, 2, 3), t["kb"], t["typ4"]), ("f555w", (0, 4, 5, 6), t["kv"], t["typ5"])):
            y = R[a, 91, b][0]/ty
            if mode == "selftest" and b == "f435w": y = y+.3*np.isin(K, ks)
            for lo in (22.5, 23, 23.5):
                m = (t["v"] >= lo) & (t["v"] < lo+.5); g = m & np.isin(K, ks); q, e, p, pe = fit(y[g], kk[g]); on, off = R[a, 91, b][1:3]; z = m & (K == ks[1])
                print(f"  {b} {lo}-{lo+.5}: real light returned a={q[0]:.2f}+-{e[0]:.2f}, guessed c={q[1]:+.2f}+-{e[1]:.2f}, pull {p:+.2f}+-{pe:.2f} | group means "+"  ".join(f"x{KS[i][b == 'f555w']}: {tmean(y[m & (K == i)]):.2f}" for i in ks)+f" | star absent here: peak of at least half a typical star {np.mean(on[z] > .5*ty[z]):.2f} (same places, clean frame {np.mean(off[z] > .5*ty[z]):.2f}; n{z.sum()})")
        z = R[a, 91, "f555w"][0][br]/t["f5"][br]; oy, ox = [np.isclose(t[c][br] % 1, .5) for c in ("y", "x")]; print(f"  bright stars, F555W light returned (5x5 box): all {np.median(z):.2f}, below 70%: {(z < .7).sum()} of {len(z)}")
        for nm, g in (("on a pixel centre", ~oy & ~ox), ("half a pixel off in x", ~oy & ox), ("half a pixel off in y", oy & ~ox), ("off in both", oy & ox)): print(f"     {nm:22s} n{g.sum():3d}  median {np.median(z[g]):.2f}  below 70%: {(z[g] < .7).sum()}")
