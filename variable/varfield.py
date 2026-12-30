"""
varfield.py

Simulated star fields for ANY image set: PSF, noise, noise cut-off, star density
and brightness are arguments, per scene, instead of M32's constants. With M32's
values it gives exactly the fields of overnight/retrain/starfield.py (test.py).

An image set is described by the PSF stamp of each filter and four numbers per
filter. The network never sees counts: inputs() puts every tile in units of its
own noise and of an isolated S/N = 1 star, using the PSF it is told.
"""
import importlib.util, math, sys
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
from scipy.ndimage import affine_transform
H = Path(__file__).resolve().parent; MY = H.parent; sys.path.insert(0, str(MY))
_s = importlib.util.spec_from_file_location("sf_retrain", MY/"overnight/retrain/starfield.py"); S = importlib.util.module_from_spec(_s); _s.loader.exec_module(S); S.HERE = MY/"overnight/sim/new"
SIZE = 45; FREQ = (.1, .2, .3, .4)

def m32_psf(b):
    p = np.nan_to_num(S.fits.getdata(MY/S.PSFS[b]).astype(float)).squeeze(); return np.pad(p/p.sum(), (SIZE-31)//2)
def warp(p, size=1., ratio=1., angle=0.):
    """the PSF `size` times as wide, stretched to axis ratio `ratio`, about its centre pixel"""
    if size == 1 and ratio == 1: return p
    c, s = math.cos(angle), math.sin(angle); R = np.array([[c, -s], [s, c]]); q = math.sqrt(ratio); m = R@np.diag([1/q, q])@R.T/size; o = np.full(2, SIZE//2); w = affine_transform(p, m, offset=o-m@o, order=3); return w/w.sum()
def analytic(fwhm, kind, beta=3., halo=.2):
    y, x = np.indices((SIZE, SIZE))-SIZE//2; r2 = x*x+y*y+0.; g = lambda w: np.exp(-4*math.log(2)*r2/w**2)/w**2
    p = (1+r2/(fwhm/2)**2*(2**(1/beta)-1))**-beta if kind == "moffat" else (1-halo)*g(fwhm)+halo*g(2.5*fwhm); return p/p.sum()
def otf(p, N):
    q = np.zeros((N, N)); q[:SIZE, :SIZE] = p; return np.fft.rfft2(np.roll(q, (-(SIZE//2),)*2, (0, 1))).astype(np.complex64)
def describe(p):
    """PSF -> numbers: light concentration, transfer at four frequencies, elongation along two axes"""
    y, x = np.indices(p.shape)-SIZE//2; w = p*np.exp(-(x*x+y*y)/18); w = w/w.sum(); k = np.hypot(np.fft.fftfreq(64)[:, None], np.fft.rfftfreq(64)[None]); T = abs(otf(p, 64)); xx, yy, xy = (w*x*x).sum(), (w*y*y).sum(), (w*x*y).sum()
    return np.array([.5*math.log((p**2).sum()), *[T[abs(k-f) < .02].mean() for f in FREQ], 3*(xx-yy)/(xx+yy), 6*xy/(xx+yy)])
REF = np.stack([describe(m32_psf(b)) for b in (0, 1)]); NV, NS, VC = S.NOISE, S.NSLOPE, (9., S.VCUT)

class ImageSet:
    """truth: PSF pair that blurs the stars; told: PSF pair the method is given; noise, slope: variance factors; cut: noise cut-off (9 = none)"""
    def __init__(s, truth=None, told=None, noise=(1., 1.), slope=(1., 1.), cut=VC):
        s.truth = truth or [m32_psf(0), m32_psf(1)]; s.told = told or s.truth; s.noise, s.slope, s.cut = noise, slope, cut
        s.ps2 = [float((p**2).sum()) for p in s.told]; s.psf_numbers = np.stack([describe(p) for p in s.told])-REF

def random_set(rng):
    while True:
        size = math.exp(rng.uniform(math.log(.7), math.log(1.4)))
        if not (.72 < size < .78 or 1.25 < size < 1.35): break
    ratio, ang = rng.uniform(1, 1.2), rng.uniform(0, math.pi); extra = np.exp(rng.normal(0, .06, 2)); err = 1+rng.uniform(-.04, .04)
    if rng.random() < .6: base = [m32_psf(b) for b in (0, 1)]
    else: h = rng.uniform(.05, .35); base = [analytic(f, "gauss", halo=h) for f in (3.24, 3.7)]
    t = [warp(base[b], size*extra[b], ratio, ang) for b in (0, 1)]; told = [warp(base[b], size*extra[b]*err, ratio, ang) for b in (0, 1)]
    both = math.exp(rng.uniform(math.log(.25), math.log(4))); n = tuple(both*np.exp(rng.normal(0, .3, 2)))
    cut = tuple(9. if rng.random() < .5 else rng.uniform(.22, .45) for _ in (0, 1)); cut = VC if rng.random() < .3 else cut
    return ImageSet(t, told, n, tuple(np.exp(rng.normal(0, .3, 2))), cut)

class Batch:
    """image sets as tensors for grid size N; one row per scene"""
    def __init__(s, sets, N):
        f = lambda a: torch.tensor(np.array(a), dtype=torch.float32); s.sets = sets
        s.truth = torch.tensor(np.stack([[otf(p, N) for p in q.truth] for q in sets])); s.told = torch.tensor(np.stack([[otf(p, N) for p in q.told] for q in sets]))
        s.noise = f([q.noise for q in sets])*f(NV); s.slope = f([q.slope for q in sets])*f(NS); s.cut = f([q.cut for q in sets]); s.ps2 = f([q.ps2 for q in sets]); s.num = f([q.psf_numbers for q in sets])
    def pick(s, i):
        o = object.__new__(Batch); [setattr(o, k, getattr(s, k)[i]) for k in ("truth", "told", "noise", "slope", "cut", "ps2", "num")]; return o
    @property
    def one(s): return (s.noise/s.ps2).sqrt()                                           # light of an isolated S/N = 1 star, as told

class VarField(S.StarField):
    def __init__(s, patch=96, pad=16, seed=0):
        L = S.HERE/"m32_starlist_v2.npy"; small = S.StarField(stars=L, seed=7); keep = S.StarField.scenes; S.StarField.scenes = lambda self, n, **k: (torch.zeros(1, 2, 4, 4), None, None)
        super().__init__(stars=L, patch=patch, pad=pad, seed=seed); S.StarField.scenes = keep; s.ped = small.ped; fy, fx = np.fft.fftfreq(s.N)[:, None], np.fft.rfftfreq(s.N)[None]; s.k = torch.tensor(np.hypot(fy, fx), dtype=torch.float32)
    def fields(self, B, density=None, bright=None, plain=False):
        """StarField.scenes with per-scene PSF, noise, slope and cut-off taken from Batch B. Same random calls in the same order."""
        n = len(B.noise); N, Fi, dev = self.N, self.fine, self.dev; D = torch.ones(n) if plain else torch.exp(math.log(.7)+self.rand(n)*math.log(1.5/.7)); D = D if density is None else D*density
        c = torch.poisson(D*self.density*N*N, generator=self.gen).long(); s = torch.repeat_interleave(torch.arange(n), c); m = len(s)
        mag = self.mag[torch.randint(0, len(self.mag), (m,), generator=self.gen)].clone(); pos = self.rand(m, 2)*N
        if not plain:
            mag += (self.rand(n)*.6-.3)[s][:, None]; mag[:, 0] += (.05*self.randn(n))[s]+.1*self.randn(m)
            wild = (self.rand(n) < .25)[s]; mag[:, 0] = torch.where(wild, mag[:, 1]-.6+2.2*self.rand(m), mag[:, 0])
        if bright is not None: mag += bright[s][:, None]
        shift = torch.tensor(S.OFFSET)+(0 if plain else (self.rand(n, 2)-.5)*.4); im, tr, st = [], [], []
        for b in (0, 1):
            f = S.SCALE[b]*S.EXPT*10**(-.4*(mag[:, b]-S.ZP[b])); q = (pos+(shift[s] if not plain else shift) if b == 0 else pos) % N
            fi = torch.round((q-.5)*Fi).long() % self.fm; fine = self._splat(s*self.fm**2+fi[:, 1]*self.fm+fi[:, 0], f, n*self.fm**2).view(n, self.fm, self.fm)
            G = torch.fft.rfft2(fine); h = N//2; G = torch.cat([G[:, :h, :h+1], G[:, -h:, :h+1]], 1)
            im.append(torch.fft.irfft2(G*B.truth[:, b], s=(N, N))); px = q.floor().long().clamp(max=N-1); tr.append(self._splat(s*N*N+px[:, 1]*N+px[:, 0], f, n*N*N).view(n, N, N)); st.append((s, q-self.pad-.5, f))
        u = self.randn(n) if not plain else torch.zeros(n); o = []; g = self.randn(n, N, N); g = torch.stack([g, .95*g+.31*self.randn(n, N, N)]); ga = torch.ones(n) if plain else 1.4*self.rand(n)**.5
        for b in (0, 1):
            amp = 1. if plain else torch.exp((self.rand(n)-.5)*math.log(1.9 if b else 1.4))[:, None, None]
            sky = S.SKY[b]-self.ped[b]+S.SKY_SPREAD[b]*1.3*(u+(0 if plain else .3*self.randn(n))); lev = im[b]+sky[:, None, None]+torch.fft.irfft2(torch.fft.rfft2(g[b]*ga[:, None, None])*B.truth[:, b], s=(N, N))*S.FAINT[b]**.5
            nv, sl = B.noise[:, b, None, None], B.slope[:, b, None, None]; var = torch.maximum(nv+sl*(lev-S.SKY[b]), .4*nv)*amp; z = lev+self.randn(n, N, N)*var.sqrt()
            low = self.k[None] < B.cut[:, b, None, None]
            if not bool(low.all()): z = torch.fft.irfft2(torch.fft.rfft2(z)*low, s=(N, N))
            o.append(z)
        c = np.s_[:, :, self.pad:self.pad+self.P, self.pad:self.pad+self.P]; return torch.stack(o, 1)[c], torch.stack(tr, 1)[c], st

def inputs(o, B, told=None, pad=16):
    """observed (n, 2, P, P) -> 6 input maps in noise units, descriptor vector (n, 18). `told` = Batch of what the network is told, on the padded grid."""
    B = told or B; x = F.pad(o, (pad,)*4, mode="reflect"); N = x.shape[-1]; med = o.flatten(2).median(2).values[:, :, None, None]; x = x-med; pix = B.noise.sqrt()[:, :, None, None]; X = torch.fft.rfft2(x); K = B.told; w = 1/B.one[:, :, None, None]
    mf = torch.fft.irfft2(X*K.conj(), s=(N, N))/(B.noise*B.ps2).sqrt()[:, :, None, None]; wi = torch.fft.irfft2(X*K.conj()/(K.abs()**2+.02), s=(N, N))*w; c = np.s_[:, :, pad:-pad, pad:-pad]
    maps = torch.stack([torch.asinh(x/(2*pix))[c]/3, torch.asinh(mf)[c]/3, torch.asinh(wi*3)[c]/3], 2).flatten(1, 2)
    y = (x[c]/pix).flatten(2); crowd = torch.log((y-y.median(2, keepdim=True).values).abs().median(2).values)-.4
    d = torch.cat([B.num.flatten(1), torch.log(B.slope/B.noise.sqrt())-torch.log(torch.tensor(NS)/torch.tensor(NV).sqrt()), 4*(B.cut.clamp(max=.5)-torch.tensor([.5, S.VCUT])), crowd], 1); return maps, d
