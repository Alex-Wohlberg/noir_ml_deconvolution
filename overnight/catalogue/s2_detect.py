"""Scan of detection image, sub-pixel centre, flux window and residual correction. Frames 1, 2."""
from catlib import *
from s1_resid import resid
from scipy.ndimage import map_coordinates
G = lambda im, w: tfilt(lambda q: gaussian_filter(q, w), im) if w else im
def subpix(k, y, x):
    p = np.pad(k, 1, mode="edge"); y1, x1 = y+1, x+1; c = p[y1, x1]
    f = lambda a, b: np.clip((b-a)/2/np.maximum(2*c-a-b, 1e-9), -.5, .5); return x+f(p[y1, x1-1], p[y1, x1+1]), y+f(p[y1-1, x1], p[y1+1, x1])
at = lambda m, y, x: map_coordinates(m, [y, x], order=1, mode="nearest")
_mem = {}
def maps(m, s, win):
    """flux map: 'box' or a number = Gaussian window sigma, scaled so a one-pixel star keeps its flux in the 3x3 sense."""
    if (m, s, win) not in _mem:
        o = {}
        for b in BANDS:
            im = image(m, s, b)
            if win == "box": o[b] = box(im)
            else: g = np.exp(-(np.arange(-3, 4)**2)/2/win**2); g = np.outer(g, g); g /= (g**2).sum()/g.sum() if 0 else g[2:5, 2:5].mean(); from scipy.ndimage import convolve; o[b] = tfilt(lambda q: convolve(q, g/1., mode="nearest"), im.astype(np.float64))
        _mem.clear() if len(_mem) > 8 else None; _mem[m, s, win] = o
    return _mem[m, s, win]
def build(m, s, w=0, sub=True, win="box", alpha=0., comb=0.):
    """w: detection smoothing; comb: weight of F435W in the detection image (in S/N units)."""
    n = noise(); dv = G(image(m, s, V), w); det = dv
    if comb: nt = stitch(np.repeat(np.repeat((n[V]/n[B])[:, None, None], 128, 1), 128, 2)); det = dv+comb*nt*G(image(m, s, B), w)
    y, x = np.nonzero(tmax(det)); t = tile_of(y, x); fx, fy = subpix(det, y, x) if sub else (x*1., y*1.); F = maps(m, s, win); f = {}
    for b in BANDS: f[b] = at(F[b], fy, fx) if sub and win != "box" else F[b][y, x]; f[b] = f[b]+alpha*at(resid(m, s, b), fy, fx) if alpha else f[b]
    c = make(fx, fy, f[V], f[B], f[V]/n[V][t], f[B]/n[B][t]); return c
def line(tag, cats, ref, T, cfg=(("V", 1), ("both", 1), ("V", 2), ("both", 2)), S=DEV):
    v = T["v"]; P = (v >= 22.5) & (v < 24); out = f"{tag:34s}"
    zp = zeros(cats, S)
    for name, i in cfg:
        out += f" | {name}{SIZES[name][i]//1000}"
        for rad in (1., 1.5):
            k = (name, i, rad)
            if k not in ref: ref[k] = score(ref["cats"], S, name, SIZES[name][i], rad)
            o = score(cats, S, name, SIZES[name][i], rad, zp); out += " %+5.1f"%diff(o, ref[k], P)[0]+("(%+.0f,%+.0f)"%tuple(diff(o, ref[k], (v >= a) & (v < a+.5))[0] for a in (23, 23.5)))
            if rad == 1 and i == 1: g = np.isfinite(o[2]) & np.isfinite(ref[k][2]) & (v >= 22) & (v < 23); out += " c%.3f"%(mad(o[2][g])/mad(ref[k][2][g]))
    print(out, flush=True)
if __name__ == "__main__":
    T = truth(DEV); refs = {m: {"cats": {s: baseline(m, s) for s in (0,)+DEV}} for m in ("avg4", "rival")}
    print("points gained over the SAME method's plain catalogue, 22.5-24 (23-23.5, 23.5-24) at 1 and 1.5 px; c = colour scatter ratio 22-23")
    go = lambda m, **k: line(m+" "+" ".join(f"{a}={b}" for a, b in k.items()), {s: build(m, s, **k) for s in (0,)+DEV}, refs[m], T)
    for m in ("avg4", "rival"):
        for k in (dict(), dict(w=.5), dict(w=.7), dict(w=1.), dict(w=.7, win=.8), dict(w=.7, win=1.), dict(w=.7, win=1.3), dict(w=.7, win=1.7), dict(w=.7, alpha=.3), dict(w=.7, alpha=.6), dict(w=.7, alpha=1.), dict(w=.7, comb=.5), dict(w=.7, comb=1.)): go(m, **k)
