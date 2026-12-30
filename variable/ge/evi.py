"""
evi.py      Method E for ANY image set (copied from overnight/2026-12-29_night/evidence/evidence.py and generalised; the statistics are explained there).

    m = Model(psf, noise, slope, cut)            what the method is TOLD: PSF pair (2,45,45), noise variance at the image's median level, extra variance per unit of light, noise cut-off (cycles/px, 9 = none)
    m = estimate(images, m)                      measures the unresolved starlight (its variance in both filters and their correlation) from the images themselves
    cat = catalogue(observed, start, m, opts)    start = (p, f): the network's peaks and their 3x3 light in counts, F435W and F555W

Nothing of M32 or of the simulator is used but UNITS, the project's definition of "S/N 1" (2.57 / 2.6 times the bare photon-noise unit), so every threshold is a number of sigma.

UNRESOLVED STARLIGHT. Stars too faint for any list act as noise with the PSF's own blur, alike in both filters: C(f) = [[N_B + V_B|k_B|^2, r sqrt(V_B V_V) k_B k_V*], [., N_V + V_V|k_V|^2]].
V_B, V_V and r are found by restricted maximum likelihood on patches without very bright stars: the fitted stars' light and places are free, and the determinant of their normal matrix accounts for the noise the
fit swallows. A plain power spectrum of the residual would come out far too low, because a crowded fit swallows most of it.
"""
import os; os.environ.setdefault("OMP_NUM_THREADS", "1")
import copy, ctypes, subprocess, sys; sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
from scipy import fft as sf
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.ndimage import gaussian_filter, maximum_filter, spline_filter
from scipy.optimize import minimize
from scipy.spatial import cKDTree
OPT = dict(T_add=3., T_keep=3., eps=.03, start=1., core=24, margin=8, rounds=6, apart=6., spring=.7, dmin=1., fmin=.02, T_dead=2.)
NP = 63; K = 2*NP; NF = 60                         # stamps: PSF on 63 px, sampled every half pixel
HERE = Path(__file__).resolve().parent; _so = HERE/"work/stamps.so"; _c = HERE/"stamps.c"
if not _so.exists() or _so.stat().st_mtime < _c.stat().st_mtime: _so.parent.mkdir(exist_ok=True); subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", str(_c), "-o", f"{_so}.{os.getpid()}", "-lm"], check=True); os.replace(f"{_so}.{os.getpid()}", _so)
_L = ctypes.CDLL(str(_so)); _f = lambda a: a.ctypes.data_as(ctypes.c_void_p)
UNITS = np.array([2.567, 2.567])                   # set by common.py from variable/score.py's UNIT and the F435W equivalent

class Model:
    def __init__(s, psf, noise, slope, cut, V=None, rho=.95):
        s.psf, s.noise, s.slope, s.cut = np.array(psf, float), np.array(noise, float), np.array(slope, float), np.array(cut, float); s.ps2 = (s.psf**2).sum((1, 2)); s.SD = UNITS*np.sqrt(s.noise/s.ps2); s.set(30*s.noise if V is None else V, rho)
    def set(s, V, rho): s.V, s.rho = np.array(V, float), float(rho); s._t = s._k = s._a = None; s._w = {}; return s
    def copy(s): return copy.copy(s).set(s.V, s.rho)
    def otf(s, b, h, w):
        n = s.psf.shape[1]; q = np.zeros((h, w)); q[:n, :n] = s.psf[b]; F = np.fft.fft2(np.roll(q, (-(n//2),)*2, (0, 1))); g = np.hypot(np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None]) < s.cut[b]; return F*g, g
    def whitener(s, h, w):
        """L^-1 (C = L L^H) as (a, c, d): z0 = a y0, z1 = c y0 + d y1; zero at frequencies a filter does not have"""
        if (h, w) not in s._w:
            (k0, g0), (k1, g1) = s.otf(0, h, w), s.otf(1, h, w); l00 = np.sqrt(s.noise[0]+s.V[0]*abs(k0)**2); l10 = s.rho*np.sqrt(s.V[0]*s.V[1])*k1*k0.conj()/l00; l11 = np.sqrt(s.noise[1]+s.V[1]*abs(k1)**2-abs(l10)**2); s._w[h, w] = g0/l00, -l10/(l00*l11)*g0*g1, g1/l11
            s.logdet = 2*(np.log(l00[g0]).sum()+np.log(l11[g1]).sum())/(h*w)
        return s._w[h, w]
    def templates(s):
        """spline coefficients of the whitened unit star: F435W light in channel 0, F435W light in channel 1, F555W light in channel 1"""
        if s._t is None:
            a, c, d = s.whitener(NP, NP); k0, k1 = s.otf(0, NP, NP)[0], s.otf(1, NP, NP)[0]; f = np.fft.fftfreq(NP, 1/NP).astype(int); s._t = []; u = np.fft.fftfreq(NP); ph = np.exp(-2j*np.pi*31*(u[:, None]+u[None]))
            for t in (a*k0, c*k0, d*k1): q = np.zeros((K, K), complex); q[np.ix_(f, f)] = t*ph; s._t.append(np.ascontiguousarray(spline_filter(4*np.fft.ifft2(q).real, 3, mode="grid-wrap").astype(np.float32)))
        return s._t
    def stamps(s, x, y, h, w):
        """unit stars at x, y on an h x w patch, whitened: for each template an array (3: value, d/dx, d/dy; n; h; w)"""
        x, y = np.ascontiguousarray(x, float), np.ascontiguousarray(y, float); out = []
        for c in s.templates(): T = np.empty((3, len(x), h, w), np.float32); _L.stamps(_f(c), K, len(x), _f(x), _f(y), h, w, *(_f(q) for q in T)); out.append(T)
        return out
    def kernels(s):
        if s._k is None: t = [q[0, 0] for q in s.stamps(np.array([19.]), np.array([19.]), 39, 39)]; f = lambda z: sf.rfft2(np.roll(np.pad(z, (0, NF-39)), (-19, -19), (0, 1))).conj(); s._k = [f(z) for z in (*t, t[0]**2, t[1]**2, t[2]**2, t[1]*t[2])]
        return s._k
    def whiten(s, obs, eps=0., med=None):
        """whitened images and their inverse variance (below 1 under bright stars; eps: error of the PSF as a share of the light). med: the image's median level"""
        p = 32; med = np.median(obs, (1, 2)) if med is None else med; y = np.pad(obs.astype(float), ((0, 0), (p, p), (p, p)), mode="reflect"); Y = [np.fft.fft2(y[b]-med[b]) for b in (0, 1)]; a, c, d = s.whitener(*y.shape[1:]); z = np.stack([np.fft.ifft2(a*Y[0]).real, np.fft.ifft2(c*Y[0]+d*Y[1]).real])[:, p:-p, p:-p]
        return z.astype(np.float32), s.weight(obs, eps, med)
    def weight(s, obs, eps, med): L = np.stack([gaussian_filter(q.astype(float), .7)-m for q, m in zip(obs, med)]); n = s.noise[:, None, None]; return (n/(np.maximum(n+s.slope[:, None, None]*L, .4*n)+(eps*np.maximum(L, 0))**2)).astype(np.float32)
    def alone(s):
        """error of an isolated star's light in both filters, same definition as sig"""
        if s._a is None: q = Patch(np.zeros((2, 52, 52), np.float32), np.ones((2, 52, 52), np.float32), np.array([26.]), np.array([26.]), 100*s.SD[None], OPT, s); q.own(); s._a = q.sig[0]
        return s._a

class Patch:
    def __init__(s, z, iv, x, y, f, o, m):
        s.o, s.m, s.z, s.iv, (s.h, s.w) = o, m, z, iv, z.shape[1:]; s.x, s.y, s.f, s.sky = x.copy(), y.copy(), f.copy(), np.zeros(2); s.x0, s.y0 = x.copy(), y.copy(); s.new = np.zeros(len(x), bool); s.E = np.zeros(len(x)); s.sig = np.zeros((len(x), 2)); s.fr = np.ones(len(x)); s.chi = np.nan
    def stamps(s): return s.m.stamps(s.x, s.y, s.h, s.w)
    def cost(s, T):
        f = s.f.astype(np.float32); r = s.z-np.stack([np.tensordot(f[:, 0], T[0][0], 1), np.tensordot(f[:, 0], T[1][0], 1)+np.tensordot(f[:, 1], T[2][0], 1)])-s.sky[:, None, None].astype(np.float32); return r, float((r*r*s.iv).sum()+((s.x-s.x0)**2+(s.y-s.y0)**2).sum()/s.o["spring"]**2)
    def system(s, T, r, off=None):
        """normal matrix and gradient; order x, y, F435W light, F555W light, 2 constants. Light held at zero is taken out (off: a fixed choice of what is held)"""
        n = len(s.x); N = np.zeros((4*n+2, 4*n+2)); g = np.zeros(4*n+2); s.col = []; f0, f1 = s.f.astype(np.float32).T[:, :, None, None]; one = np.ones((1, s.h, s.w), np.float32); a, b, c = T; I = np.arange(4*n+2)
        for q, i, M in ((0, np.r_[I[:3*n], 4*n], (f0*a[1], f0*a[2], a[0], one)), (1, np.r_[I[:4*n], 4*n+1], (f0*b[1]+f1*c[1], f0*b[2]+f1*c[2], b[0], c[0], one))):
            M = np.concatenate(M).reshape(len(i), -1); w = s.iv[q].ravel(); W = M*np.sqrt(w); N[np.ix_(i, i)] += W@W.T; M *= w; g[i] += M@r[q].ravel(); s.col.append((i, M))
        d = np.zeros(4*n+2); d[:2*n] = s.o["spring"]**-2; g[:n] -= (s.x-s.x0)*d[0] if n else 0; g[n:2*n] -= (s.y-s.y0)*d[0] if n else 0
        if off is None: off = np.r_[np.zeros(2*n, bool), s.f[:, 0] <= 0, s.f[:, 1] <= 0, [False]*2] & (g <= 0)
        N[off] = 0; N[:, off] = 0; d[off] = 1.; g[off] = 0; s.off = off; N[np.diag_indices_from(N)] += d+1e-12*np.diag(N); return N, g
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
        """E, first guess of the light and frac for one more star at every pixel of [a:e, a:e], zero elsewhere"""
        k = s.m.kernels(); n = len(s.x); T = s.stamps(); r, _ = s.cost(T); N, g = s.system(T, r); L = np.linalg.cholesky(N); y = solve_triangular(L, g, lower=True, check_finite=False); box = np.s_[..., a:min(e, s.h), a:min(e, s.w)]; H, W = min(e, s.h)-a, min(e, s.w)-a
        fw = lambda im: sf.rfft2(im, (NF, NF)); bk = lambda F: sf.irfft2(F, (NF, NF))[box].reshape(*F.shape[:-2], H*W); (i0, Q0), (i1, Q1) = s.col; F0, F1 = (fw(Q.reshape(-1, s.h, s.w)) for Q in (Q0, Q1)); w0, w1 = fw(s.iv[0]), fw(s.iv[1]); R0, R1 = fw(r[0]*s.iv[0]), fw(r[1]*s.iv[1])
        B = np.zeros((2, 4*n+2, H*W)); B[0][i0] = bk(F0*k[0]); B[0][i1] += bk(F1*k[1]); B[1][i1] = bk(F1*k[2]); B[:, s.off] = 0; u0, u1 = (solve_triangular(L, q, lower=True, check_finite=False) for q in B)
        t = [bk(w0*k[3]+w1*k[4]), bk(w1*k[5])]; G = [np.maximum(t[b]-(u**2).sum(0), 1e-12*t[b]) for b, u in ((0, u0), (1, u1))]; e2, f = pair(G, bk(w1*k[6])-(u0*u1).sum(0), (bk(R0*k[0]+R1*k[1])-y@u0, bk(R1*k[2])-y@u1)); fr = np.minimum(G[0]/t[0], G[1]/t[1]); e2[fr < s.o["fmin"]] = 0; o = [np.zeros(z+(s.h, s.w)) for z in ((), (2,), ())]
        for q, z in zip(o, (np.sqrt(np.maximum(np.nan_to_num(e2), 0)), f, fr)): q[box] = z.reshape(q.shape[:-2]+(H, W))
        return o
    def own(s):
        """evidence of every present star: chi^2 lost if it is taken out and all others respond. sig: error of each filter's light, everything else free"""
        n = len(s.x); T = s.stamps(); r, _ = s.cost(T); N, g = s.system(T, r); Q = cho_solve(cho_factor(N, lower=True), np.eye(4*n+2)); i = np.arange(n)[:, None]+n*np.arange(4)[None]; P = np.linalg.inv(Q[i[:, :, None], i[:, None, :]])[:, 2:, 2:]
        s.sig = 1/np.sqrt(np.maximum(np.stack([P[:, 0, 0]-P[:, 0, 1]**2/P[:, 1, 1], P[:, 1, 1]-P[:, 0, 1]**2/P[:, 0, 0]], 1), 1e-30)); return np.sqrt(np.maximum(np.einsum("ni,nij,nj->n", s.f, P, s.f), 0))
    def add(s, lo, hi):
        """one round: put stars on the maxima of the evidence map between lo and hi (core plus a little)"""
        E, f, fr = s.evidence_map(max(lo-3, 0), hi+3)
        if len(s.x): yy, xx = np.indices(E.shape); d, _ = cKDTree(np.c_[s.x, s.y]).query(np.c_[xx.ravel(), yy.ravel()]); E[d.reshape(E.shape) < s.o["dmin"]] = 0
        pk = (E >= maximum_filter(E, 5)) & (E > s.o["T_add"]); y, x = np.nonzero(pk); i = np.argsort(-E[y, x]); y, x = y[i], x[i]
        if len(x) > 1: D = np.hypot(x[:, None]-x, y[:, None]-y) < s.o["apart"]; k = np.ones(len(x), bool); [k.__setitem__(q, not (D[q, :q] & k[:q]).any()) for q in range(1, len(x))]; x, y = x[k], y[k]
        if len(x) == 0: return 0
        z = len(x); s.x, s.y = np.r_[s.x, x], np.r_[s.y, y]; s.x0, s.y0 = np.r_[s.x0, x], np.r_[s.y0, y]; s.f = np.r_[s.f, f[:, y, x].T]; s.new = np.r_[s.new, np.ones(z, bool)]; s.fr = np.r_[s.fr, fr[y, x]]; s.E = np.r_[s.E, np.zeros(z)]; s.sig = np.r_[s.sig, np.zeros((z, 2))]; return z
    def keep(s, k): s.x, s.y, s.x0, s.y0, s.f, s.new, s.fr, s.E, s.sig = (a[k] for a in (s.x, s.y, s.x0, s.y0, s.f, s.new, s.fr, s.E, s.sig))
    def swap(s):
        """a start star left without evidence between the two stars that replaced it goes; the nearest added star takes over its identity"""
        a = np.flatnonzero(s.new); dead = np.flatnonzero(~s.new & (s.E < s.o["T_dead"])); k = np.ones(len(s.x), bool)
        for i in dead:
            if len(a) == 0: break
            d = np.hypot(s.x[a]-s.x0[i], s.y[a]-s.y0[i]); j = d.argmin()
            if d[j] < 2.5: q = a[j]; s.x[i], s.y[i], s.f[i], s.x0[i], s.y0[i] = s.x[q], s.y[q], s.f[q], s.x0[q], s.y0[q]; k[q] = False; a = np.delete(a, j)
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
    """max over f >= 0 of 2 g.f - f'Gf for 2x2 G = [[G0,x],[x,G1]]"""
    det = np.maximum(G[0]*G[1]-x*x, 1e-12*G[0]*G[1]); f0, f1 = (G[1]*g[0]-x*g[1])/det, (G[0]*g[1]-x*g[0])/det; both = (f0 > 0) & (f1 > 0); s0, s1 = np.maximum(g[0], 0)/G[0], np.maximum(g[1], 0)/G[1]; e0, e1 = s0**2*G[0], s1**2*G[1]
    return np.where(both, g[0]*f0+g[1]*f1, np.maximum(e0, e1)), np.stack([np.where(both, f0, s0*(e0 >= e1)), np.where(both, f1, s1*(e1 > e0))])

def around(p, f, a, b, a2, b2, edge, m, least=5.):
    """stars that belong to the patch [a:a2, b:b2] (up to `edge` px outside) and the light, whitened, of those just beyond that are brighter than S/N `least`"""
    d = np.maximum(np.maximum(b-p[:, 0], p[:, 0]-(b2-1)), np.maximum(a-p[:, 1], p[:, 1]-(a2-1))); out = np.flatnonzero((d > edge) & (d < 15) & (f[:, 1] > least*m.SD[1])); ins = np.flatnonzero(d <= edge)
    if len(out) == 0: return ins, 0
    T = m.stamps(p[out, 0]-b, p[out, 1]-a, a2-a, b2-b); q = f[out].astype(np.float32); return ins, np.stack([np.tensordot(q[:, 0], T[0][0], 1), np.tensordot(q[:, 0], T[1][0], 1)+np.tensordot(q[:, 1], T[2][0], 1)])
def catalogue(obs, start, m, opts=None, cells=None, raw=False):
    """cells: only these core corners; raw: the bare table, for `finish` after several parts are stacked.  -> dict: x, y, f (counts, F435W and F555W), E (evidence, sigma), sig (errors of the light), frac, added, src (index into start, -1 = added)"""
    o = {**OPT, **(opts or {})}; p, f = start; idx = np.flatnonzero(f[:, 1] > o["start"]*m.SD[1]); p, f = p[idx], np.maximum(f[idx], .1*m.SD); z, iv = m.whiten(obs, o["eps"]); H, W = obs.shape[1:]; g, c = o["margin"], o["core"]; R = [np.zeros((0, 12))]
    for i, j in cells or [(i, j) for i in range(0, H, c) for j in range(0, W, c)]:
        a, b, a2, b2 = max(0, i-g), max(0, j-g), min(H, i+c+g), min(W, j+c+g); ins, far = around(p, f, a, b, a2, b2, .5, m); n = len(ins); s = Patch(z[:, a:a2, b:b2]-far, iv[:, a:a2, b:b2], p[ins, 0]-b, p[ins, 1]-a, f[ins], o, m).run(min(i-a, j-b), max(i-a, j-b)+c); X, Y = s.x+b, s.y+a; own = lambda x, y: (x >= j-.5) & (x < j+c-.5) & (y >= i-.5) & (y < i+c-.5)
        src = np.r_[idx[ins], np.full(len(X)-n, -1)]; k = np.r_[own(p[ins, 0], p[ins, 1]), own(X[n:], Y[n:])]; R.append(np.c_[X, Y, s.f, s.E, s.fr, np.full(len(X), i*10000+j), src, np.full(len(X), s.chi/(2*s.h*s.w)), s.sig, s.new][k])
    return np.concatenate(R) if raw else finish(np.concatenate(R))
def finish(q):
    add = q[:, 7] < 0; ok = np.ones(len(q), bool)
    for a, b in cKDTree(q[:, :2]).query_pairs(1., output_type="ndarray") if len(q) else ():           # an added star may be found by two neighbouring patches: keep the stronger
        if add[a] and add[b] and ok[a] and ok[b] and q[a, 6] != q[b, 6]: ok[a if q[a, 4] < q[b, 4] else b] = False
    q, add = q[ok], add[ok]; return dict(x=q[:, 0], y=q[:, 1], f=q[:, 2:4], E=q[:, 4], frac=q[:, 5], added=add, src=q[:, 7].astype(int), chi=q[:, 8], sig=q[:, 9:11])

def estimate(images, m, n=32, size=40, rounds=3, start=1., eps=.03, seed=0, log=None):
    """images: list of (observed, p, f). Restricted maximum likelihood for the unresolved starlight, on n patches of size x size px shared over the images. -> Model with V, rho set"""
    r = np.random.default_rng(seed); m = m.copy(); g = 32; o = {**OPT, "eps": eps}; C = []
    for q, (obs, p, f) in enumerate(images):
        k = f[:, 1] > start*m.SD[1]; p, f = p[k], np.maximum(f[k], .1*m.SD); H, W = obs.shape[1:]; med = np.median(obs, (1, 2)); w = m.weight(obs, eps, med)
        for _ in range(12*n//len(images)): i, j = r.integers(g, H-g-size), r.integers(g, W-g-size); d = np.maximum(abs(p[:, 0]-j-size/2), abs(p[:, 1]-i-size/2)); C.append((max(f[d < size/2+6, 1].max(initial=0)/m.SD[1], 60.), len(C), obs[:, i-g:i+size+g, j-g:j+size+g]-med[:, None, None], w[:, i:i+size, j:j+size], p-[j, i], f))
    C.sort(key=lambda c: c[:2]); C = C[:n]; P = []                                         # patches without stars above S/N 60 if there are enough of them, else the quietest
    N0 = size+2*g; Y = [np.fft.fft2(c[2]) for c in C]
    def data(t, c, y): a, b, d = t.whitener(N0, N0); z = np.stack([np.fft.ifft2(a*y[0]).real, np.fft.ifft2(b*y[0]+d*y[1]).real])[:, g:-g, g:-g].astype(np.float32); ins, far = around(c[4], c[5], 0, 0, size, size, 4., t, 0.); return z-far, ins
    def start_fit(t):
        for k, (c, y) in enumerate(zip(C, Y)):
            z, ins = data(t, c, y)
            if len(P) <= k: P.append(Patch(z, c[3], c[4][ins, 0], c[4][ins, 1], c[5][ins], o, t))
            P[k].m, P[k].z = t, z; P[k].fit(8)
    def like(v):
        t = m.copy().set(np.exp([v[0]+v[1], v[0]])*m.noise[1], np.tanh(v[2])); L = 0
        for s, c, y in zip(P, C, Y): s.m = t; s.z = data(t, c, y)[0]; q = len(s.x); off = np.r_[np.zeros(2*q, bool), s.f[:, 0] <= 0, s.f[:, 1] <= 0, False, False]; T = s.stamps(); res, c0 = s.cost(T); N, h = s.system(T, res, off); B = np.linalg.cholesky(N); u = solve_triangular(B, h, lower=True); L += c0-u@u+2*np.log(np.diag(B)).sum()+size**2*t.logdet
        return L
    v = np.array([np.log(m.V[1]/m.noise[1]), np.log(m.V[0]/m.V[1]), np.arctanh(m.rho)])
    for k in range(rounds):
        start_fit(m); d = .8 if k == 0 else .3; s = minimize(like, v, method="Nelder-Mead", options=dict(initial_simplex=v+d*np.vstack([np.zeros(3), np.eye(3)]), maxfev=45 if k == 0 else 25, xatol=.03, fatol=.5)); v = s.x; v[2] = np.clip(v[2], -3, 3); m.set(np.exp([v[0]+v[1], v[0]])*m.noise[1], np.tanh(v[2]))
        if log: log(f"      round {k+1}: V {m.V.round(0)}, correlation {m.rho:.3f}, {len(P)} patches, {np.mean([len(p.x) for p in P]):.0f} stars each")
    return m
