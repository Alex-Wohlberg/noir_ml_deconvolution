"""One table of candidates per frame with physical features, for every method."""
from s2_detect import *
from s2_detect import _mem
def nms(x, y, h, r=1.2):
    """drop a candidate if a higher one lies within r px"""
    o = np.argsort(-h); T_ = cKDTree(np.c_[x, y]); pr = T_.query_pairs(r, output_type="ndarray"); bad = np.zeros(len(x), bool); lo = np.where(h[pr[:, 0]] < h[pr[:, 1]], pr[:, 0], pr[:, 1]); bad[lo] = True; return ~bad
def table(m, s, w=.7, comb=.5):
    tag = m if isinstance(m, str) else "+".join(f"{a}{q}" for a, q in m); f = CACHE/f"tab_{tag}_{s or 0}_{w}_{comb}.npz"
    if f.exists(): guard(s); return dict(np.load(f))
    n = noise(); nt = stitch(np.repeat(np.repeat((n[V]/n[B])[:, None, None], 128, 1), 128, 2)); im = {b: image(m, s, b) for b in BANDS}; det = G(im[V], w)+comb*nt*G(im[B], w)
    y, x = np.nonzero(tmax(det)); fx, fy = subpix(det, y, x); t = tile_of(y, x); o = dict(x=fx, y=fy, ix=x, iy=y, t=t, h=det[y, x]/n[V][t])
    for b in BANDS:
        N = n[b][t]; o["s"+b] = box(im[b])[y, x]/N
        for win in (.8, 1., 1.3, 1.7): o[f"w{win}{b}"] = at(maps(m, s, win)[b], fy, fx)/N
        _mem.clear(); o["a5"+b] = tfilt(lambda q: 25*uniform_filter(q, 5), im[b].astype(float))[y, x]/N; o["bg"+b] = (gaussian_filter(np.clip(im[b], 0, None), 4)*50)[y, x]/N
        if isinstance(m, str): o["d"+b] = at(resid(m, s, b), fy, fx)/N
        if m == "avg4":
            q = np.stack([box(image(f"r{k}", s, b))[y, x] for k in range(4)])/N; o["rs"+b] = q.std(0, ddof=1); o["rm"+b] = q.min(0); o["r"+b] = q.T
            o["solo"+b] = box(image("solo", s, b))[y, x]/N; o["old"+b] = box(image("old4", s, b))[y, x]/N; o["riv"+b] = at(maps("rival", s, 1.3)[b], fy, fx)/N; _mem.clear()
    if m == "avg4":   # number of runs with their own peak within 1 px, and how far those peaks wander
        dd = []
        for k in range(4):
            dk = G(image(f"r{k}", s, V), w)+comb*nt*G(image(f"r{k}", s, B), w); yy, xx = np.nonzero(tmax(dk)); d, _ = cKDTree(np.c_[subpix(dk, yy, xx)]).query(np.c_[fx, fy]); dd.append(d)
        dd = np.array(dd); o["nrun"] = (dd <= 1).sum(0); o["wander"] = np.sqrt((np.minimum(dd, 2)**2).mean(0))
    P = np.c_[fx, fy]; k = min(9, len(P)); d, j = cKDTree(P).query(P, k); br = o["h"][j] > o["h"][:, None]; br[:, 0] = False; o["dbright"] = np.where(br.any(1), d[np.arange(len(P)), br.argmax(1)], 6.).clip(0, 6)
    g = np.where(d[:, 1:] < 6, np.clip(o["h"][j[:, 1:]], 0, None)*np.exp(-d[:, 1:]**2/2/1.8**2), 0).sum(1); o["crowd"] = g/np.maximum(o["h"], .1)
    np.savez(f, **{k: v.astype(np.float32) for k, v in o.items()}); return o
def cat(o, sv=None, sb=None, fv=None, fb=None):
    """catalogue from a table; sv/sb = ranking significances, fv/fb = brightness in S/N units (default the 3x3 box)"""
    n = noise(); t = o["t"].astype(int); sv = o["s"+V] if sv is None else sv; sb = o["s"+B] if sb is None else sb; fv = o["s"+V] if fv is None else fv; fb = o["s"+B] if fb is None else fb
    return make(o["x"], o["y"], fv*n[V][t], fb*n[B][t], sv, sb)
if __name__ == "__main__":
    for m in ("avg4", "rival"):
        for s in (0,)+DEV: o = table(m, s); print(m, s, len(o["x"]), flush=True)
