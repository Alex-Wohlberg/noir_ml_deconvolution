"""
starfield.py

Endless simulated M32 fields, drawn on the GPU while training, matched to the
REAL frames instead of to the one simulated frame.

Each scene draws stars from m32_starlist_v2.npy (see starlist_make_v2.py) at new random
positions and renders both bands with the PSFs, noise and sky the solver meets
on the real frames, in the units the real tiles are stored in (raw counts x
SCALE). Then each band is handed out as one training example:

  ideal   sharp image of that band: one pixel per star, asinh-encoded
  cond    3 channels: this band's observed tile, the OTHER band's observed
          tile, and a flag (0 = F435W, 1 = F555W)

WHY THESE CHOICES (measured with `python starfield.py check`)
 - One star field was reused for every epoch before; here none ever repeats.
 - The real F555W frame has no power above 0.27 cycles/px. The old simulation
   had white noise there, so its network learned to use detail that the real
   frame does not contain. Here F555W noise is cut off as in the real frame.
 - Star counts, sky level and faint unresolved starlight follow the real frames.
 - Observed = PSF * ideal + sky exactly (gain 1), so the network and the
   solver's data term agree about how bright a star is.
 - COLOURS ARE SCRAMBLED: a quarter of the scenes give every star a random
   colour. Otherwise the network could guess a star's F435W brightness from its
   F555W one, and the CMD would look tight because it was assumed, not measured.
 - The two bands are offset as in the real frames, plus a random shift, so the
   network cannot rely on perfect registration.
"""
import math, sys
from pathlib import Path
import numpy as np
import torch
from astropy.io import fits

HERE = Path(__file__).resolve().parent
BANDS = ("f435w", "f555w"); PSFS = ("psf_m32_v2_centred.fits", "psf_m32v_v2_centred.fits")
SCALE = (.745, .9224)                              # raw counts -> network units (--scale-a of the _sc datasets)
EXPT, ZP = 1279., (24.57534891938532, 25.199960712395324)
SKY = (207.168, 401.)                              # level of the simulated tiles; F555W was 385.664, 4% below the pixel median of the real tiles (399.6)
SKY_SPREAD = (12., 36.)                            # tile-to-tile scatter of that level
NOISE = (1000., 1500.)                             # noise variance at the median level (F555W: before the cut-off)
NSLOPE = (2.79, 3.46)                              # extra variance per unit of light above it: 3.75 per raw count
FAINT = (3.0e4, 1.03e5)                             # light too smooth to separate beyond the stars in the list: variance per pixel before blurring (not in `ideal`); refitted with m32_starlist_v2.npy
VCUT = .26                                         # F555W noise cut-off, cycles/px
OFFSET = (0., 0.)                                    # F435W minus F555W position beyond what the two PSF files already hold: 0 within 0.03 px (review/retrain_check.md); was (-.046, .122)
SIGMA_DET = (421., 881.)                           # flux of an isolated S/N = 1 star
NORM = [dict(observed=dict(method="asinh", median=m, beta=68.287974, lo_s=-2.615495, hi_s=7.654147),
             ideal=dict(method="asinh", median=0., beta=150., lo_s=0., hi_s=10.376988)) for m in (207.1682586669922, 385.66412353515625)]

def encode(x, n): return (torch.asinh((x-n["median"])/n["beta"])-n["lo_s"])/(n["hi_s"]-n["lo_s"])
def decode(z, n): return n["median"]+n["beta"]*torch.sinh(z*(n["hi_s"]-n["lo_s"])+n["lo_s"])

class StarField:
    def __init__(self, stars=HERE/"m32_starlist_v2.npy", device="cpu", patch=128, pad=16, fine=4, seed=0):
        self.P, self.pad, self.fine, self.N, self.dev = patch, pad, fine, patch+2*pad, device
        s = np.load(stars); self.mag = torch.tensor(s, dtype=torch.float32, device=device); self.density = len(s)/2048**2
        self.gen = torch.Generator(device).manual_seed(seed); N = self.N; k = []
        for f in PSFS:
            p = np.nan_to_num(fits.getdata(HERE/f).astype(float)).squeeze(); p /= p.sum(); q = np.zeros((N, N)); h, w = p.shape; q[:h, :w] = p; k.append(np.fft.rfft2(np.roll(q, (-(h//2), -(w//2)), (0, 1))))
        self.otf = torch.tensor(np.stack(k), dtype=torch.complex64, device=device)
        fy, fx = np.fft.fftfreq(N)[:, None], np.fft.rfftfreq(N)[None]; self.low = torch.tensor(np.hypot(fy, fx) < VCUT, device=device); self.fm = N*fine
        self.ped = torch.zeros(2, device=device); g = self.gen.get_state(); o = self.scenes(64, plain=True, noise=False)[0]      # starlight's own median level
        self.ped = o.transpose(0, 1).reshape(2, -1).median(1).values-torch.tensor(SKY, device=device); self.gen.set_state(g)
    def rand(self, *s): return torch.rand(*s, device=self.dev, generator=self.gen)
    def randn(self, *s): return torch.randn(*s, device=self.dev, generator=self.gen)
    def _splat(self, idx, w, n):
        return torch.zeros(n, device=self.dev).index_add_(0, idx, w)
    def scenes(self, n, plain=False, noise=True):
        """n scenes -> observed, ideal (n, 2, P, P) in network flux units, plus star lists."""
        N, F, dev = self.N, self.fine, self.dev; D = torch.ones(n, device=dev) if plain else torch.exp(math.log(.7)+self.rand(n)*math.log(1.5/.7))
        c = torch.poisson(D*self.density*N*N, generator=self.gen).long(); s = torch.repeat_interleave(torch.arange(n, device=dev), c); m = len(s)
        mag = self.mag[torch.randint(0, len(self.mag), (m,), device=dev, generator=self.gen)].clone(); pos = self.rand(m, 2)*N     # x, y
        if not plain:
            mag += (self.rand(n)*.6-.3)[s][:, None]                                    # whole-scene brightness
            mag[:, 0] += (.05*self.randn(n))[s]+.1*self.randn(m)                       # small colour freedom everywhere
            wild = (self.rand(n) < .25)[s]; mag[:, 0] = torch.where(wild, mag[:, 1]-.6+2.2*self.rand(m), mag[:, 0])
        shift = torch.tensor(OFFSET, device=dev)+(0 if plain else (self.rand(n, 2)-.5)*.4); im, tr, st = [], [], []
        for b in (0, 1):
            f = SCALE[b]*EXPT*10**(-.4*(mag[:, b]-ZP[b])); q = (pos+(shift[s] if not plain else shift) if b == 0 else pos) % N
            fi = torch.round((q-.5)*F).long() % self.fm; fine = self._splat(s*self.fm**2+fi[:, 1]*self.fm+fi[:, 0], f, n*self.fm**2).view(n, self.fm, self.fm)
            G = torch.fft.rfft2(fine); h = N//2; G = torch.cat([G[:, :h, :h+1], G[:, -h:, :h+1]], 1)       # keep the native frequencies
            im.append(torch.fft.irfft2(G*self.otf[b], s=(N, N))); px = q.floor().long().clamp(max=N-1); tr.append(self._splat(s*N*N+px[:, 1]*N+px[:, 0], f, n*N*N).view(n, N, N)); st.append((px, f))
        u = self.randn(n) if not plain else torch.zeros(n, device=dev); o = []; g = self.randn(n, N, N); g = torch.stack([g, .95*g+.31*self.randn(n, N, N)]); ga = torch.ones(n, device=dev) if plain else 1.4*self.rand(n)**.5
        for b in (0, 1):
            amp = 1. if plain else torch.exp((self.rand(n)-.5)*math.log(1.9 if b else 1.4))[:, None, None]
            sky = SKY[b]-self.ped[b]+SKY_SPREAD[b]*1.3*(u+(0 if plain else .3*self.randn(n))); lev = im[b]+sky[:, None, None]+torch.fft.irfft2(torch.fft.rfft2(g[b]*ga[:, None, None])*self.otf[b], s=(N, N))*FAINT[b]**.5
            var = (NOISE[b]+NSLOPE[b]*(lev-SKY[b])).clamp(min=.4*NOISE[b])*amp; z = lev+noise*self.randn(n, N, N)*var.sqrt()
            if b: z = torch.fft.irfft2(torch.fft.rfft2(z)*self.low, s=(N, N))      # the real F555W frame is cut off here, light and noise alike
            o.append(z)
        c = np.s_[:, :, self.pad:self.pad+self.P, self.pad:self.pad+self.P]
        return torch.stack(o, 1)[c], torch.stack(tr, 1)[c], (s, st, mag)
    def batch(self, n, drop_other=.15):
        """n training examples (n/2 scenes x 2 bands): ideal z (n,1,P,P), cond (n,3,P,P), ideal flux, band."""
        o, t, _ = self.scenes(n//2); z = torch.stack([encode(o[:, b], NORM[b]["observed"]) for b in (0, 1)], 1); own, oth, fl, idl = [], [], [], []
        for b in (0, 1): own.append(z[:, b]); oth.append(z[:, 1-b]); fl.append(torch.full_like(z[:, b], b)); idl.append(t[:, b])
        own, oth, fl, idl = map(torch.cat, (own, oth, fl, idl)); oth = oth*(self.rand(len(oth)) >= drop_other)[:, None, None]
        return encode(idl, NORM[0]["ideal"])[:, None], torch.stack([own, oth, fl], 1), idl[:, None], fl[:, 0, 0].long()

def psd(t):
    """Median power spectrum of 64 px tiles (robust to bright stars), per frequency ring."""
    w = np.outer(np.hanning(64), np.hanning(64)); w /= np.sqrt((w**2).mean()); P = abs(np.fft.fft2((t-np.median(t, (1, 2), keepdims=True))*w))**2/4096
    k = np.hypot(np.fft.fftfreq(64)[:, None], np.fft.fftfreq(64)[None]); return np.array([np.median(P, 0)[(k >= a) & (k < a+.05)].mean()/np.log(2) for a in np.arange(.02, .52, .05)])

if __name__ == "__main__" and sys.argv[1:] == ["check"]:
    from rl_rival import D, FILES, rd
    sf = StarField(); o, t, _ = sf.scenes(256, plain=True); o = o.numpy(); cut = lambda x: x[:, :128, :128].reshape(-1, 2, 64, 2, 64).swapaxes(2, 3).reshape(-1, 64, 64)
    print("ring centre (cycles/px)     "+" ".join(f"{x+.025:8.2f}" for x in np.arange(.02, .52, .05)))
    for b in (0, 1):
        r = rd(FILES[BANDS[b]][0])*SCALE[b]; r += (207.168-191.151*.745, 385.664-364.484*.9224)[b]
        r = np.stack([r[i:i+128, j:j+128] for i in range(0, 2048, 128) for j in range(0, 2048, 128)])
        for n, x in (("real", r), ("new sim", o[:, b])):
            print(f"{BANDS[b]} {n:8s} power     "+" ".join(f"{v:8.0f}" for v in psd(cut(x)))+"\n                  percentiles 1/5/16/50/84/95/99/99.9: "+" ".join(f"{v:.0f}" for v in np.percentile(x, [1, 5, 16, 50, 84, 95, 99, 99.9])))
