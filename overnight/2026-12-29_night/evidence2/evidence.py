"""
evidence.py      Method E: a star list from the network's peaks PLUS the stars that the observed pixels demand.

    cat = catalogue(observed, network, opts)

observed (2,H,W): F435W, F555W in network units.  network (2,H,W): predicted light in the same units, sky removed.
Returns a dict of arrays: x, y (pixel-index units: a star at 10.0 sits on the centre of pixel 10), f (n,2) fitted light,
net (n,2) the network's 3x3 light (0 for added stars), added (bool), E evidence in sigma, frac (see below), src (index of the
network peak, -1 for added stars).

THE NOISE IS NOT ONLY PHOTON NOISE. Stars too faint for any list (and the smooth starlight) flicker with the PSF's own blur and are
nearly the same in both filters. Below 0.15 cycles/px this is 10-50 times the photon noise. Ignoring it makes every faint bump a
"7 sigma" star (first version: 72% of the 5-7 sigma additions were not stars). So both images are first whitened TOGETHER:
    C(f) = [[N_B + V_B|k_B|^2, V_x k_B k_V*], [., N_V + V_V|k_V|^2]] = L L^H,   z = L^-1 y,
and the stars' templates get the same treatment. After that the noise is white with variance 1 (more under bright stars).

In patches (core + margin), one position per star:
1 Start from the network's peaks.  2 Damped Gauss-Newton on all positions and light (light >= 0; weak spring to the start
position; free constant per channel).  3 Evidence map for one more star at every pixel: the drop in chi^2 with every present
star's light and position free to respond (Schur complement; light >= 0 in both filters).  4 Add the strongest maxima above
T_add, refit, repeat.  5 Drop added stars whose own evidence is below T_keep.
`frac` is the share of an added star's template that its neighbours cannot imitate (1 = isolated).
"""
import os; os.environ.setdefault("OMP_NUM_THREADS", "1")
import ctypes, subprocess, sys; sys.dont_write_bytecode = True
from pathlib import Path
import importlib.util
import numpy as np
from scipy import fft as sf
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.ndimage import gaussian_filter, maximum_filter, spline_filter, uniform_filter
from scipy.spatial import cKDTree
MY = Path(__file__).resolve().parents[3]
_s = importlib.util.spec_from_file_location("sfr", MY/"overnight/retrain/starfield.py"); S = importlib.util.module_from_spec(_s); _s.loader.exec_module(S)
SD = np.array(S.SIGMA_DET); NOISE, SLOPE, SKY = map(np.array, (S.NOISE, S.NSLOPE, S.SKY))
CONF, RHO = np.array([3.3e4, 1.37e5]), .96         # light^2 per pixel of what no list can hold: starfield.FAINT + stars fainter than F555W 24.6; its correlation between the filters
OPT = dict(T_add=5., T_keep=5., eps=0., start=1., conf=1., psf=None, reg=None, off=(0., 0.), core=24, margin=8, rounds=6, apart=6., spring=.7, dmin=1., fmin=.02, T_dead=2.)
PADK, NP = 16, 63; K = 2*NP                        # PSF 31 px, padded to 63 px, sampled every half pixel

PSF = [np.pad(p/p.sum(), PADK) for f in S.PSFS for p in [np.nan_to_num(S.fits.getdata(MY/f).astype(float)).squeeze()]]
_D = {}
def psfs(name):
    """(classes, 2, 63, 63): PSF of both filters for stars of rising brightness. name: None = the project's files, one class; else a file made by psf2d.py from isolated stars of the clean frame:
    D = 2-D correction for all stars, optional C (classes, 2, 63, 63) = the part that depends on brightness, lo = lowest F555W S/N of each class."""
    if name not in _D: z = None if name is None else np.load(Path(__file__).resolve().parent/name); P = np.stack(PSF)[None]; _D[name] = (P, np.zeros(1)) if z is None else (P+z["D"]+z["C"], z["lo"]) if "C" in z else (P+z["D"], np.zeros(1))
    return _D[name][0]
def classes(f, name):
    """brightness class of stars of light f (n, 2)"""
    psfs(name); return np.maximum(np.searchsorted(_D[name][1], f[:, 1]/SD[1], side="right")-1, 0)
def otf(b, h, w, psf=None, cl=0):
    """Transfer function of PSF b on an h x w grid (h, w >= 63); F555W without the frequencies the frame does not have."""
    q = np.zeros((h, w)); q[:NP, :NP] = psfs(psf)[cl, b]; F = np.fft.fft2(np.roll(q, (-(NP//2), -(NP//2)), (0, 1))); return F*(np.hypot(np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None]) < S.VCUT) if b else F
def whitener(h, w, key):
    """L^-1 on an h x w grid as (a, c, d): z0 = a y0, z1 = c y0 + d y1."""
    conf, psf = key; k0, k1 = otf(0, h, w, psf), otf(1, h, w, psf); V = CONF*conf; l00 = np.sqrt(NOISE[0]+V[0]*abs(k0)**2); l10 = RHO*np.sqrt(V[0]*V[1])*k1*k0.conj()/l00; l11 = np.sqrt(NOISE[1]+V[1]*abs(k1)**2-abs(l10)**2); inb = abs(k1) > 0; return 1/l00, -l10/(l00*l11)*inb, inb/l11
def setup(key, cl=0):
    """Spline coefficients of the three whitened templates: F435W light in channel 0, F435W light in channel 1, F555W light in channel 1, for stars of class cl (the whitening filter is the same for all)."""
    a, c, d = whitener(NP, NP, key); k0, k1 = otf(0, NP, NP, key[1], cl), otf(1, NP, NP, key[1], cl); f = np.fft.fftfreq(NP, 1/NP).astype(int); out = []; ph = np.exp(-2j*np.pi*31*(np.fft.fftfreq(NP)[:, None]+np.fft.fftfreq(NP)[None]))
    for t in (a*k0, c*k0, d*k1): q = np.zeros((K, K), complex); q[np.ix_(f, f)] = t*ph; out.append(np.ascontiguousarray(spline_filter(4*np.fft.ifft2(q).real, 3, mode="grid-wrap").astype(np.float32)))
    return out
_so = Path(__file__).resolve().parent/"work/stamps.so"; _c = _so.parents[1]/"stamps.c"
if not _so.exists() or _so.stat().st_mtime < _c.stat().st_mtime: _so.parent.mkdir(exist_ok=True); subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", str(_c), "-o", str(_so)+".tmp", "-lm"], check=True); os.replace(str(_so)+".tmp", _so)
_L = ctypes.CDLL(str(_so)); _f = lambda a: a.ctypes.data_as(ctypes.c_void_p); _C = {}
def stamps(x, y, h, w, key=(1., None), off=(0., 0.), cl=None):
    """Unit stars at x, y on an h x w patch, whitened: for each of the three templates an array (3: value, d/dx, d/dy; n; h; w).
    off: where F435W light falls relative to F555W here (x, y in px)."""
    cl = np.zeros(len(x), int) if cl is None else cl; P = [(np.asarray(x+a, float), np.asarray(y+b, float)) for a, b in (off, off, (0., 0.))]; out = [np.empty((3, len(x), h, w), np.float32) for _ in P]
    for u in np.unique(cl):
        k = np.flatnonzero(cl == u); C = _C.setdefault((key, u), None) or _C.__setitem__((key, u), setup(key, u)) or _C[key, u]; whole = len(k) == len(x)
        for c, (X, Y), T in zip(C, P, out):
            t = T if whole else np.empty((3, len(k), h, w), np.float32); X, Y = np.ascontiguousarray(X[k]), np.ascontiguousarray(Y[k]); _L.stamps(_f(c), K, len(k), _f(X), _f(Y), h, w, *(_f(q) for q in t))
            if not whole: T[:, k] = t
    return out
def whiten(obs, o):
    """Whitened images z and their inverse variance (below 1 under bright stars; eps: error of the PSF as a share of the light)."""
    p = 32; y = np.pad(obs.astype(float), ((0, 0), (p, p), (p, p)), mode="reflect"); m = np.median(obs, (1, 2)); Y = [np.fft.fft2(y[b]-m[b]) for b in (0, 1)]; a, c, d = whitener(*y.shape[1:], key(o)); z = np.stack([np.fft.ifft2(a*Y[0]).real, np.fft.ifft2(c*Y[0]+d*Y[1]).real])[:, p:-p, p:-p]; iv = []
    for b in (0, 1): L = gaussian_filter(obs[b].astype(float), .7); v = np.maximum(NOISE[b]+SLOPE[b]*(L-SKY[b]), .4*NOISE[b])+(o["eps"]*np.maximum(L-m[b], 0))**2; iv.append(NOISE[b]/v)
    return z.astype(np.float32), np.stack(iv).astype(np.float32)

NF = 60; _K = {}
def key(o): return o["conf"], o["psf"]
def kernels(conf):
    """FFTs that correlate a patch with the unit star at every pixel: the three templates and the products needed for its norm."""
    if conf not in _K:
        t = [q[0, 0] for q in stamps(np.array([19.]), np.array([19.]), 39, 39, conf)]; f = lambda z: sf.rfft2(np.roll(np.pad(z, (0, NF-39)), (-19, -19), (0, 1))).conj(); _K[conf] = [f(z) for z in (*t, t[0]**2, t[1]**2, t[2]**2, t[1]*t[2])]
    return _K[conf]

class Patch:
    def __init__(s, z, iv, x, y, f, o):
        s.o, s.z, s.iv, (s.h, s.w) = o, z, iv, z.shape[1:]; s.x, s.y, s.f, s.sky = x.copy(), y.copy(), f.copy(), np.zeros(2); s.x0, s.y0 = x.copy(), y.copy(); s.new = np.zeros(len(x), bool); s.E = np.zeros(len(x)); s.sig = np.zeros((len(x), 2)); s.fr = np.ones(len(x)); s.cl = classes(f, o["psf"]); s.chi = np.nan
    def stamps(s): return stamps(s.x, s.y, s.h, s.w, key(s.o), s.o["off"], s.cl)
    def cost(s, T):
        f = s.f.astype(np.float32); r = s.z-np.stack([np.tensordot(f[:, 0], T[0][0], 1), np.tensordot(f[:, 0], T[1][0], 1)+np.tensordot(f[:, 1], T[2][0], 1)])-s.sky[:, None, None].astype(np.float32); return r, float((r*r*s.iv).sum()+((s.x-s.x0)**2+(s.y-s.y0)**2).sum()/s.o["spring"]**2)
    def system(s, T, r):
        """Normal matrix and gradient; order x, y, F435W light, F555W light, 2 constants. Light held at zero is taken out."""
        n = len(s.x); N = np.zeros((4*n+2, 4*n+2)); g = np.zeros(4*n+2); s.col = []; f0, f1 = s.f.astype(np.float32).T[:, :, None, None]; one = np.ones((1, s.h, s.w), np.float32); a, b, c = T; I = np.arange(4*n+2)
        for q, i, M in ((0, np.r_[I[:3*n], 4*n], (f0*a[1], f0*a[2], a[0], one)), (1, np.r_[I[:4*n], 4*n+1], (f0*b[1]+f1*c[1], f0*b[2]+f1*c[2], b[0], c[0], one))):
            M = np.concatenate(M).reshape(len(i), -1); w = s.iv[q].ravel(); W = M*np.sqrt(w); N[np.ix_(i, i)] += W@W.T; M *= w; g[i] += M@r[q].ravel(); s.col.append((i, M))
        d = np.zeros(4*n+2); d[:2*n] = s.o["spring"]**-2; g[:n] -= (s.x-s.x0)*d[0]; g[n:2*n] -= (s.y-s.y0)*d[0]
        off = np.r_[np.zeros(2*n, bool), s.f[:, 0] <= 0, s.f[:, 1] <= 0, [False]*2] & (g <= 0); N[off] = 0; N[:, off] = 0; d[off] = 1.; g[off] = 0; s.off = off       # light held at zero while the pixels push it down
        N[np.diag_indices_from(N)] += d+1e-12*np.diag(N); return N, g
    def fit(s, it):
        n = len(s.x); lam = 1e-3; T = s.stamps(); r, c = s.cost(T)
        for k in range(it):
            N, g = s.system(T, r); D = np.diag(N).copy()
            for _ in range(5):
                M = N.copy(); M[np.diag_indices_from(M)] += lam*D; st = cho_solve(cho_factor(M, lower=True, check_finite=False), g, check_finite=False); old = s.x, s.y, s.f, s.sky
                s.x, s.y = s.x+np.clip(st[:n], -.4, .4), s.y+np.clip(st[n:2*n], -.4, .4); s.f = np.maximum(s.f+st[2*n:4*n].reshape(2, n).T, 0); s.sky = s.sky+st[4*n:]
                T2 = s.stamps(); r2, c2 = s.cost(T2)
                if c2 <= c: break
                s.x, s.y, s.f, s.sky = old; lam *= 10
            else: break
            dc = c-c2; T, r, c, lam = T2, r2, c2, max(lam/10, 1e-5)
            if dc < .3: break
        s.chi = c
    def evidence_map(s, a=0, e=99):
        """E (h,w), first guess of the light (2,h,w) and frac (h,w) for one more star at every pixel of [a:e, a:e], zero elsewhere."""
        k = list(kernels(key(s.o))); u, v = np.fft.fftfreq(NF)[:, None], np.fft.rfftfreq(NF)[None]; ph = np.exp(2j*np.pi*(u*s.o["off"][1]+v*s.o["off"][0])).astype(np.complex64); k[0], k[1] = k[0]*ph, k[1]*ph; n = len(s.x); T = s.stamps(); r, _ = s.cost(T); N, g = s.system(T, r); L = np.linalg.cholesky(N); y = solve_triangular(L, g, lower=True, check_finite=False); box = np.s_[..., a:min(e, s.h), a:min(e, s.w)]; H, W = min(e, s.h)-a, min(e, s.w)-a
        fw = lambda im: sf.rfft2(im, (NF, NF)); bk = lambda F: sf.irfft2(F, (NF, NF))[box].reshape(*F.shape[:-2], H*W); (i0, Q0), (i1, Q1) = s.col; F0, F1 = (fw(Q.reshape(-1, s.h, s.w)) for Q in (Q0, Q1)); w0, w1 = fw(s.iv[0]), fw(s.iv[1]); R0, R1 = fw(r[0]*s.iv[0]), fw(r[1]*s.iv[1])
        B = np.zeros((2, 4*n+2, H*W)); B[0][i0] = bk(F0*k[0]); B[0][i1] += bk(F1*k[1]); B[1][i1] = bk(F1*k[2]); B[:, s.off] = 0; u0, u1 = (solve_triangular(L, q, lower=True, check_finite=False) for q in B)
        t = [bk(w0*k[3]+w1*k[4]), bk(w1*k[5])]; G = [np.maximum(t[b]-(u**2).sum(0), 1e-12*t[b]) for b, u in ((0, u0), (1, u1))]; e2, f = pair(G, bk(w1*k[6])-(u0*u1).sum(0), (bk(R0*k[0]+R1*k[1])-y@u0, bk(R1*k[2])-y@u1)); fr = np.minimum(G[0]/t[0], G[1]/t[1]); e2[fr < s.o["fmin"]] = 0; o = [np.zeros(z+(s.h, s.w)) for z in ((), (2,), ())]
        for q, z in zip(o, (np.sqrt(np.maximum(np.nan_to_num(e2), 0)), f, fr)): q[box] = z.reshape(q.shape[:-2]+(H, W))
        return o
    def own(s):
        """Evidence of every present star: chi^2 lost if it is taken out and all others respond."""
        n = len(s.x); T = s.stamps(); r, _ = s.cost(T); N, g = s.system(T, r); Q = cho_solve(cho_factor(N, lower=True), np.eye(4*n+2)); i = np.arange(n)[:, None]+n*np.arange(4)[None]; P = np.linalg.inv(Q[i[:, :, None], i[:, None, :]])[:, 2:, 2:]
        s.sig = 1/np.sqrt(np.maximum(np.stack([P[:, 0, 0]-P[:, 0, 1]**2/P[:, 1, 1], P[:, 1, 1]-P[:, 0, 1]**2/P[:, 0, 0]], 1), 1e-30))       # error of each filter's light with the other filter, all neighbours and the sky free
        return np.sqrt(np.maximum(np.einsum("ni,nij,nj->n", s.f, P, s.f), 0))
    def add(s, lo, hi):
        """One round: put stars on the maxima of the evidence map between lo and hi (core plus a little)."""
        E, f, fr = s.evidence_map(max(lo-3, 0), hi+3)
        if len(s.x): yy, xx = np.indices(E.shape); d, _ = cKDTree(np.c_[s.x, s.y]).query(np.c_[xx.ravel(), yy.ravel()]); E[d.reshape(E.shape) < s.o["dmin"]] = 0      # masked before the maxima are taken
        pk = (E >= maximum_filter(E, 5)) & (E > s.o["T_add"]); y, x = np.nonzero(pk); i = np.argsort(-E[y, x]); y, x = y[i], x[i]
        if len(x) > 1: D = np.hypot(x[:, None]-x, y[:, None]-y) < s.o["apart"]; k = np.ones(len(x), bool); [k.__setitem__(q, not (D[q, :q] & k[:q]).any()) for q in range(1, len(x))]; x, y = x[k], y[k]   # strongest first: one star per neighbourhood and round
        if len(x) == 0: return 0
        s.x, s.y = np.r_[s.x, x], np.r_[s.y, y]; s.x0, s.y0 = np.r_[s.x0, x], np.r_[s.y0, y]; s.f = np.r_[s.f, f[:, y, x].T]; s.new = np.r_[s.new, np.ones(len(x), bool)]; s.E = np.zeros(len(s.x)); s.sig = np.zeros((len(s.x), 2)); s.fr = np.r_[s.fr, fr[y, x]]; s.cl = np.r_[s.cl, classes(f[:, y, x].T, s.o["psf"])]; return len(x)
    def keep(s, k): s.x, s.y, s.x0, s.y0, s.f, s.new, s.fr, s.E, s.sig, s.cl = (a[k] for a in (s.x, s.y, s.x0, s.y0, s.f, s.new, s.fr, s.E, s.sig, s.cl))
    def swap(s):
        """A start star left without evidence between the two stars that replaced it goes; the nearest added star takes over its identity."""
        a = np.flatnonzero(s.new); dead = np.flatnonzero(~s.new & (s.E < s.o["T_dead"])); k = np.ones(len(s.x), bool)
        for i in dead:
            if len(a) == 0: break
            d = np.hypot(s.x[a]-s.x0[i], s.y[a]-s.y0[i]); j = d.argmin()
            if d[j] < 2.5: q = a[j]; s.x[i], s.y[i], s.f[i], s.x0[i], s.y0[i] = s.x[q], s.y[q], s.f[q], s.x0[q], s.y0[q]; s.cl[i] = s.cl[q]; k[q] = False; a = np.delete(a, j)
        if not k.all(): s.keep(k)
        return not k.all()
    def run(s, lo, hi):
        s.fit(12)
        for _ in range(s.o["rounds"]):
            if not s.add(lo, hi): break
            s.fit(7)
        for _ in range(6):
            if len(s.x) == 0: return s
            s.E = s.own()
            if s.swap(): s.fit(3); continue
            w = np.flatnonzero(s.new & (s.E < s.o["T_keep"]))
            if len(w) == 0: return s
            w = w[np.argsort(s.E[w])][:max(1, len(w)//2)]; k = np.ones(len(s.x), bool); k[w] = False; s.keep(k); s.fit(3)
        s.E = s.own() if len(s.x) else s.E; s.keep(~(s.new & (s.E < s.o["T_keep"]))); return s

def pair(G, x, g):
    """max over f >= 0 of 2 g.f - f'Gf for 2x2 G = [[G0,x],[x,G1]]."""
    det = np.maximum(G[0]*G[1]-x*x, 1e-12*G[0]*G[1]); f0, f1 = (G[1]*g[0]-x*g[1])/det, (G[0]*g[1]-x*g[0])/det; both = (f0 > 0) & (f1 > 0); s0, s1 = np.maximum(g[0], 0)/G[0], np.maximum(g[1], 0)/G[1]; e0, e1 = s0**2*G[0], s1**2*G[1]
    return np.where(both, g[0]*f0+g[1]*f1, np.maximum(e0, e1)), np.stack([np.where(both, f0, s0*(e0 >= e1)), np.where(both, f1, s1*(e1 > e0))])

def peaks(net):
    """The project's list maker (arch_v2/lists.peaks): maxima of the 0.7 px smoothed F555W image, light-weighted 3x3 centre, 3x3 light."""
    sys.path.insert(0, str(MY/"overnight/arch_v2")); import lists as LL; q = LL.peaks(net[1], .7); i = np.rint(q["p"]).astype(int); H, W = net.shape[1:]; b = 9*uniform_filter(net[0], 3); return q["p"], np.c_[b[i[:, 1].clip(0, H-1), i[:, 0].clip(0, W-1)], q["f"]]
def grid(H, W, o): return [(i, j) for i in range(0, H, o["core"]) for j in range(0, W, o["core"])]
_R = {}
def regmap(name):
    if name not in _R: _R[name] = None if name is None else np.load(Path(__file__).resolve().parent/name)["map"]
    return _R[name]
G_ = {}
def share(z, iv, p, f, o, idx): G_.update(z=z, iv=iv, p=p, f=f, o=o, idx=idx)
def _part(cells): r = [q for i, j in cells for q in [_cell(int(i), int(j))] if len(q)]; return np.concatenate(r) if r else np.zeros((0, 11))
def _cell(i, j):
    """reg: file with the registration map between the filters (regmap.py), one value per 16 px."""
    o, z, iv, p, f = (G_[k] for k in ("o", "z", "iv", "p", "f")); H, W = z.shape[1:]; m, c = o["margin"], o["core"]; g = regmap(o["reg"]); o = o if g is None else {**o, "off": tuple(g[:, min(g.shape[1]-1, (i+c//2)//16), min(g.shape[2]-1, (j+c//2)//16)])}; a, b = max(0, i-m), max(0, j-m); a2, b2 = min(H, i+c+m), min(W, j+c+m); y = z[:, a:a2, b:b2].copy(); ins = np.zeros(0, int)
    if len(p):
        d = np.maximum(np.maximum(b-p[:, 0], p[:, 0]-(b2-1)), np.maximum(a-p[:, 1], p[:, 1]-(a2-1))); ins = np.flatnonzero(d <= .5); out = np.flatnonzero((d > .5) & (d < 15) & (f[:, 1] > 5*SD[1]))
        if len(out): T = stamps(p[out, 0]-b, p[out, 1]-a, a2-a, b2-b, key(o), o["off"], classes(f[out], o["psf"])); q = f[out].astype(np.float32); y -= np.stack([np.tensordot(q[:, 0], T[0][0], 1), np.tensordot(q[:, 0], T[1][0], 1)+np.tensordot(q[:, 1], T[2][0], 1)])       # light of bright stars just outside the patch
    n = len(ins); s = Patch(y, iv[:, a:a2, b:b2], p[ins, 0]-b, p[ins, 1]-a, f[ins], o).run(min(i-a, j-b), max(i-a, j-b)+c); X, Y = s.x+b, s.y+a; own = lambda x, y: (x >= j-.5) & (x < j+c-.5) & (y >= i-.5) & (y < i+c-.5); src = np.r_[G_["idx"][ins], np.full(len(X)-n, -1)]     # network stars stay the first n
    k = np.r_[own(p[ins, 0], p[ins, 1]), own(X[n:], Y[n:])]; return np.c_[X, Y, s.f, s.E, s.fr, np.full(len(X), i*10000+j), src, np.full(len(X), s.chi/y.size), s.sig][k]
def catalogue(obs, net, opts=None, start=None, cells=None, pool=None):
    """start: (p, f) to use instead of the network's own peaks. cells: only these core corners. pool: a map function over processes forked after `share`."""
    o = {**OPT, **(opts or {})}; p, f = start or peaks(net); k = np.flatnonzero(f[:, 1] > o["start"]*SD[1]); cells = cells or grid(*obs.shape[1:], o); share(*whiten(obs, o), p[k], np.maximum(f[k], .1*SD), o, k); kernels(key(o))
    q = _part(cells) if pool is None else np.concatenate(pool(np.array_split(np.array(cells), 48))); add = q[:, 7] < 0; ok = np.ones(len(q), bool)
    for a, b in cKDTree(q[:, :2]).query_pairs(1., output_type="ndarray") if len(q) else ():       # an added star may be found by two neighbouring patches; keep the stronger. Network stars always stay
        if add[a] and add[b] and ok[a] and ok[b] and q[a, 6] != q[b, 6]: ok[a if q[a, 4] < q[b, 4] else b] = False
    q, add = q[ok], add[ok]; src = q[:, 7].astype(int); have = len(p) > 0
    return dict(x=q[:, 0], y=q[:, 1], f=q[:, 2:4], E=q[:, 4], frac=q[:, 5], added=add, src=src, chi=q[:, 8], sig=q[:, 9:11], net=np.where(add[:, None], 0, f[np.maximum(src, 0)]) if have else np.zeros((len(q), 2)), start=p[np.maximum(src, 0)] if have else q[:, :2])
def alone(o):
    """Error of the light of an isolated star on empty sky in both filters, same definition as sig."""
    s = Patch(np.zeros((2, 52, 52), np.float32), np.ones((2, 52, 52), np.float32), np.array([26.]), np.array([26.]), 100*SD[None], {**OPT, **o}); s.own(); return s.sig[0]
