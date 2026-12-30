"""Candidate networks for the small controlled tests. Nothing here has been trained.

Every class is called like ConditionalFlatCNN:   net(x_t, cond, t)
  x_t   (n, 1, H, W)  noisy ideal image, network units
  cond  (n, 3, H, W)  [own observed, other observed, flag (0 = F435W, 1 = F555W)]
  t     (n,)          integer noise level, 0..999

  Baseline       today's design, imported unchanged
  CatalogueNet   TEST 1. One pass, no noise: a star probability, position, two brightnesses and their errors per pixel
  MeanFluxNet    TEST 2. One pass, no noise: the average image that many random runs converge to, plus its error
  RenderRefine   TEST 3. Still a noise predictor, but half way it blurs its own guess with the PSF, compares
                 it with the observed tile and hands the leftover to the second half
  LocalCrossAttention, log_sigma_time    controls for the user's two questions; not in the top three
"""
import sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
CODE = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(CODE))
import starfield as S
from train_conditional_diffusion import ConditionalFlatCNN, FiLMConvBlock, SinusoidalTimeEmbedding, cosine_alpha_bar

DIL = (1, 2, 3, 4, 6, 8, 6, 4, 3, 2, 1)
Baseline = lambda channels, dilations=DIL: ConditionalFlatCNN(channels, norm="none", dilations=dilations, cond_channels=3)
IDEAL = S.NORM[0]["ideal"]; SPAN = IDEAL["hi_s"]-IDEAL["lo_s"]; BETA = IDEAL["beta"]      # flux = BETA sinh(SPAN z)

def split_flag(cond): return cond[:, 2, 0, 0].round().long()                      # band of each row

class LogSigmaTime(nn.Module):
    """Control for the time-embedding question: smooth features of ln(sigma) instead of sin/cos of the integer t."""
    def __init__(self, dim=128, T=1000):
        super().__init__(); ab = cosine_alpha_bar(T, dtype=torch.float64); self.register_buffer("ls", (.5*torch.log((1-ab)/ab)).clamp(-6, 6).float())
        self.register_buffer("w", torch.linspace(.25, 4., dim//2))                 # slow waves only: neighbouring t look alike
    def forward(self, t): a = self.ls[t][:, None]*self.w; return torch.cat([a.sin(), a.cos()], -1)

def log_sigma_time(net):
    """Swap the embedding of any net below in place. Parameter count is unchanged."""
    net.t_embed[0] = LogSigmaTime(net.t_embed[1].in_features); return net

# ---------------------------------------------------------------- TEST 1
class CatalogueNet(ConditionalFlatCNN):
    """Per pixel: [logit p, dx, dy, a_own, a_other, log s_xy, log s_own, log s_other, link between the two brightness errors]
    a = asinh(flux / SIGMA_DET), so 1 unit is about 1.09 mag for a well measured star and it stays finite for a faint one.
    x_t and t are accepted and ignored: the input channel is zeroed so the parameter count matches the baseline."""
    OUT = 9
    def __init__(self, channels, dilations=DIL):
        super().__init__(channels, norm="none", dilations=dilations, cond_channels=3)
        self.tail = nn.Conv2d(channels, self.OUT, 3, padding=1); nn.init.zeros_(self.tail.weight)
        with torch.no_grad(): self.tail.bias.copy_(torch.tensor([-3.5, 0, 0, 1.5, 1.5, -1., 0, 0, 0]))
    def forward(self, x_t, y_cond, t): return super().forward(torch.zeros_like(x_t), y_cond, torch.zeros_like(t))

def catalogue_loss(out, cond, sid, xy, flux, r=2):
    """Minus log likelihood of a marked Poisson process: minus sum over stars of ln(density at the star) plus the expected number.
    sid (m,) row in the batch, xy (m, 2) position in px with pixel centres at +0.5, flux (m, 2) in F435W, F555W.
    Give only stars bright enough to matter (S/N above ~2 in either filter). r: a star may be claimed from r px away."""
    n, _, H, W = out.shape; band = split_flag(cond)[sid]; sd = torch.tensor(S.SIGMA_DET, device=out.device)
    a = torch.asinh(flux/sd); a = torch.stack([a.gather(1, band[:, None])[:, 0], a.gather(1, 1-band[:, None])[:, 0]], 1)
    p = xy.floor().long(); d = torch.arange(-r, r+1, device=out.device); oy, ox = torch.meshgrid(d, d, indexing="ij")
    iy, ix = p[:, 1, None]+oy.reshape(-1), p[:, 0, None]+ox.reshape(-1); ok = (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W)
    o = out[sid[:, None], :, iy.clamp(0, H-1), ix.clamp(0, W-1)]                    # (m, k, 9)
    s_xy = .05+F.softplus(o[..., 5]); ex = (xy[:, None, 0]-(ix+.5)-o[..., 1])/s_xy; ey = (xy[:, None, 1]-(iy+.5)-o[..., 2])/s_xy
    s1, s2 = .02+F.softplus(o[..., 6]), .02+F.softplus(o[..., 7]); e1 = (a[:, None, 0]-o[..., 3])/s1; e2 = (a[:, None, 1]-o[..., 4])/s2; c = .95*torch.tanh(o[..., 8])
    lg = F.logsigmoid(o[..., 0])-.5*(ex**2+ey**2)-2*s_xy.log()-.5*(e1**2-2*c*e1*e2+e2**2)/(1-c**2)-s1.log()-s2.log()-.5*torch.log1p(-c**2)-2*np.log(2*np.pi)
    return (torch.sigmoid(out[:, 0]).sum()-torch.logsumexp(lg.masked_fill(~ok, -1e4), 1).sum())/(n*H*W)

# ---------------------------------------------------------------- TEST 2
class MeanFluxNet(ConditionalFlatCNN):
    """Output channel 0: z with BETA sinh(SPAN z) = the MEAN FLUX of the pixel. Channel 1: log of the flux error in noise units."""
    def __init__(self, channels, dilations=DIL):
        super().__init__(channels, norm="none", dilations=dilations, cond_channels=3)
        self.tail = nn.Conv2d(channels, 2, 3, padding=1); nn.init.zeros_(self.tail.weight); nn.init.zeros_(self.tail.bias)
    def forward(self, x_t, y_cond, t): return super().forward(torch.zeros_like(x_t), y_cond, torch.zeros_like(t))
    @staticmethod
    def flux(out): return BETA*torch.sinh(SPAN*out[:, :1].clamp(-.2, 1.05))

def noise_sigma(cond):
    """Noise of the observed tile per pixel, from its own brightness only."""
    own, b = cond[:, :1], split_flag(cond); out = torch.empty_like(own)
    for k in (0, 1):
        i = b == k
        if i.any(): out[i] = (S.NOISE[k]+S.NSLOPE[k]*(S.decode(own[i], S.NORM[k]["observed"])-S.SKY[k])).clamp(min=.4*S.NOISE[k]).sqrt()
    return out

def mean_flux_loss(out, cond, ideal_flux):
    """Squared FLUX error with weights that depend on the observed tile ONLY. The best possible answer is then exactly the mean flux;
    weights that looked at the truth, or an error measured on the asinh scale, would make every faint star too dim."""
    s = noise_sigma(cond)*4.; e = (MeanFluxNet.flux(out)-ideal_flux)/s; ls = out[:, 1:2].clamp(-6, 6)
    return (e**2).mean()+.1*(.5*e.detach()**2*torch.exp(-2*ls)+ls).mean()

# ---------------------------------------------------------------- TEST 3
class Render(nn.Module):
    """Blur a flux image with its band's PSF (31 x 31, no learned numbers), compare with the observed tile, in noise units."""
    def __init__(self, sky_box=33):
        super().__init__(); from astropy.io import fits; k = []
        for f in S.PSFS: p = np.nan_to_num(fits.getdata(CODE/f).astype("f8")).squeeze(); k.append(p/p.sum())
        self.register_buffer("psf", torch.tensor(np.stack(k), dtype=torch.float32)); self.box = sky_box; self.calls = 2
    def blur(self, x, b, adjoint=False):
        k = self.psf if adjoint else self.psf.flip(-1, -2); out = torch.empty_like(x)              # conv2d correlates, so flip to convolve
        for q in (0, 1):
            i = b == q
            if i.any(): out[i] = F.conv2d(x[i], k[q][None, None], padding=k.shape[-1]//2)
        return out
    def forward(self, z0, cond):
        b = split_flag(cond); s = noise_sigma(cond); own = torch.empty_like(z0)
        for q in (0, 1):
            i = b == q
            if i.any(): own[i] = S.decode(cond[i, :1], S.NORM[q]["observed"])
        r = own-self.blur(BETA*torch.sinh(SPAN*z0), b); h = self.box//2                          # observed - PSF * guess
        r = (r-F.avg_pool2d(F.pad(r, (h,)*4, mode="reflect"), self.box, 1))/s                       # its local level is sky: remove it
        m = self.blur(r, b, True)/(self.psf**2).sum((1, 2)).sqrt()[b][:, None, None, None]          # significance of a star missing here
        return torch.cat([torch.asinh(r), torch.asinh(m)], 1)
    def extra_macs(self, H, W): return self.calls*H*W*self.psf.shape[-1]**2

class RenderRefine(nn.Module):
    def __init__(self, channels, dilations=DIL, split=6, t_dim=128, T=1000):
        super().__init__(); self.dilations = tuple(dilations); self.split = split
        self.t_embed = nn.Sequential(SinusoidalTimeEmbedding(t_dim), nn.Linear(t_dim, t_dim), nn.SiLU(), nn.Linear(t_dim, t_dim))
        self.head = nn.Conv2d(4, channels, 3, padding=1); self.blocks = nn.ModuleList(FiLMConvBlock(channels, d, t_dim, norm="none") for d in dilations)
        self.mid = nn.Conv2d(channels, 1, 3, padding=1); self.back = nn.Conv2d(3, channels, 3, padding=1); self.tail = nn.Conv2d(channels, 1, 3, padding=1)
        for m in (self.mid, self.back, self.tail): nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        nn.init.normal_(self.back.weight, std=1e-3)
        self.render = Render(); self.register_buffer("ab", cosine_alpha_bar(T))
    def forward(self, x_t, y_cond, t, feedback=True):
        """feedback=False keeps every weight and shuts off the physics: the matched control."""
        e = self.t_embed(t); h = self.head(torch.cat([x_t, y_cond], 1))
        for b in self.blocks[:self.split]: h = b(h, e)
        e1 = self.mid(h); a = self.ab[t][:, None, None, None]; z0 = ((x_t-(1-a).sqrt()*e1)/a.sqrt()).clamp(0, 1); self.first = e1
        f = self.render(z0, y_cond); h = h+self.back(torch.cat([z0, f if feedback else torch.zeros_like(f)], 1))
        for b in self.blocks[self.split:]: h = b(h, e)
        return e1+self.tail(h)

# ---------------------------------------------------------------- control for the attention question
class LocalXAttn(nn.Module):
    """Each pixel of this filter looks at a k x k window of the other filter's features. No LayerNorm (it would erase brightness).
    A learned 'nothing' key lets a pixel ignore the other filter."""
    def __init__(self, c, heads=4, k=5):
        super().__init__(); self.h, self.k = heads, k; self.q = nn.Conv2d(c, c, 1); self.kv = nn.Conv2d(c, 2*c, 1); self.o = nn.Conv2d(c, c, 1)
        self.pos = nn.Parameter(torch.zeros(heads, k*k)); self.null = nn.Parameter(torch.zeros(heads)); nn.init.zeros_(self.o.weight); nn.init.zeros_(self.o.bias)
    def forward(self, x, y):
        n, c, H, W = x.shape; d = c//self.h; q = self.q(x).view(n, self.h, d, 1, H*W)
        k, v = (F.unfold(u, self.k, padding=self.k//2).view(n, self.h, d, self.k**2, H*W) for u in self.kv(y).chunk(2, 1))
        a = (q*k).sum(2)/d**.5+self.pos[None, :, :, None]; a = torch.cat([a, self.null.view(1, -1, 1, 1).expand(n, -1, 1, H*W)], 2).softmax(2)[:, :, :-1]
        return x+self.o((v*a[:, :, None]).sum(3).reshape(n, c, H, W))
    def extra_macs(self, H, W): return 2*H*W*self.q.in_channels*self.k**2

class LocalCrossAttention(nn.Module):
    """Two streams (own + x_t, other) through shared-width blocks; the other filter enters only by attention, at 3 places."""
    def __init__(self, channels, dilations=DIL, t_dim=128, k=5):
        super().__init__(); self.t_embed = nn.Sequential(SinusoidalTimeEmbedding(t_dim), nn.Linear(t_dim, t_dim), nn.SiLU(), nn.Linear(t_dim, t_dim))
        self.head = nn.Conv2d(3, channels, 3, padding=1); self.head2 = nn.Conv2d(2, channels, 3, padding=1)
        self.blocks = nn.ModuleList(FiLMConvBlock(channels, d, t_dim, norm="none") for d in dilations); self.side = nn.ModuleList(FiLMConvBlock(channels, d, t_dim, norm="none") for d in (1, 2, 1))
        self.x = nn.ModuleList(LocalXAttn(channels, k=k) for _ in range(3)); self.tail = nn.Conv2d(channels, 1, 3, padding=1); nn.init.zeros_(self.tail.weight); nn.init.zeros_(self.tail.bias)
    def forward(self, x_t, y_cond, t):
        e = self.t_embed(t); f = y_cond[:, 2:]; h = self.head(torch.cat([x_t, y_cond[:, :1], f], 1)); g = self.head2(y_cond[:, 1:]); j = 0
        for i, b in enumerate(self.blocks):
            if i in (1, 4, 8): g = self.side[j](g, e); h = self.x[j](h, g); j += 1
            h = b(h, e)
        return self.tail(h)

# ---------------------------------------------------------------- counting
def count(net, H=128, W=128):
    """(parameters, multiply-adds for one H x W tile). Counts convolutions, linear layers and declared extras."""
    macs = [0]; hk = []
    for m in net.modules():
        if isinstance(m, nn.Conv2d): hk.append(m.register_forward_hook(lambda m, i, o: macs.__setitem__(0, macs[0]+o[0].numel()*m.in_channels//m.groups*m.kernel_size[0]*m.kernel_size[1])))
        elif isinstance(m, nn.Linear): hk.append(m.register_forward_hook(lambda m, i, o: macs.__setitem__(0, macs[0]+m.in_features*m.out_features)))
        elif hasattr(m, "extra_macs"): hk.append(m.register_forward_hook(lambda m, i, o: macs.__setitem__(0, macs[0]+m.extra_macs(H, W))))
    with torch.no_grad(): net(torch.zeros(1, 1, H, W), torch.zeros(1, 3, H, W), torch.zeros(1, dtype=torch.long))
    [h.remove() for h in hk]; return sum(p.numel() for p in net.parameters() if p.requires_grad), macs[0]

def match(cls, target, lo=8, hi=400, step=1):
    """Width whose parameter count is closest to target."""
    best = min(range(lo, hi, step), key=lambda c: abs(sum(p.numel() for p in cls(c).parameters())-target)) if hi-lo < 60 else None
    if best is None:
        while hi-lo > 1:
            m = (lo+hi)//2//step*step; m = max(m, lo+1) if step == 1 else m
            if m in (lo, hi): break
            lo, hi = (m, hi) if sum(p.numel() for p in cls(m).parameters()) <= target else (lo, m)
        best = min((lo, hi), key=lambda c: abs(sum(p.numel() for p in cls(c).parameters())-target))
    return best
