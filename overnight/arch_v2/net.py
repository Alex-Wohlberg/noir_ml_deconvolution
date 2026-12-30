"""
net.py - small one-call networks for the overnight test (avenue 7). CPU only, nothing here is used by the pipeline.

Input, F555W frame: both observed filters as the present network gets them, plus for each filter a matched-filter image (how
significant is a star here) and a Wiener-sharpened image. Those four are fixed linear filters: they add no information, they only
spare a small network from having to learn the PSF.
 cat   per pixel: star probability, position, both brightnesses with errors (overnight/research/models.py, catalogue_loss)
 mean  per pixel: average light in both filters; stars are then found as peaks, like every image so far. Same body, same cost.
"""
import sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
H = Path("/home/alex/noir_ml/mycode"); sys.path[:0] = [str(H/"overnight/arch_v2"), str(H/"overnight/research"), str(H)]
import starfield_pos as S
SD = torch.tensor(S.SIGMA_DET); DIL = (1, 1, 2, 3, 4, 1, 2, 3, 1, 1); B, V = 0, 1

def filters(o):
    """o (n, 2, H, W) observed light in network units -> (n, 6, H, W)."""
    n, _, h, w = o.shape; p = 16; x = F.pad(o, (p,)*4, mode="reflect"); N, M = x.shape[-2:]; out = [S.encode(o[:, V], S.NORM[V]["observed"]), S.encode(o[:, B], S.NORM[B]["observed"])]
    for b in (V, B):
        k = otf(b, N, M); y = x[:, b]-S.SKY[b]; y = y-F.avg_pool2d(F.pad(y[:, None], (32,)*4, mode="reflect"), 65, 1)[:, 0]; Y = torch.fft.rfft2(y); e2 = PS2[b]
        m = torch.fft.irfft2(Y*k.conj(), s=(N, M))/(S.NOISE[b]*e2)**.5; wi = torch.fft.irfft2(Y*k.conj()/(k.abs()**2+.02), s=(N, M))/S.SIGMA_DET[b]
        out += [torch.asinh(m[:, p:-p, p:-p])/3, torch.asinh(wi[:, p:-p, p:-p]*3)/3]
    return torch.stack(out, 1)
_K = {}; _P = []
for f in S.PSFS: q = np.nan_to_num(S.fits.getdata(H/f).astype(float)).squeeze(); _P.append(q/q.sum())
PS2 = [float((q**2).sum()) for q in _P]
def otf(b, N, M):
    if (b, N, M) not in _K: q = np.zeros((N, M)); h, w = _P[b].shape; q[:h, :w] = _P[b]; _K[b, N, M] = torch.tensor(np.fft.rfft2(np.roll(q, (-(h//2), -(w//2)), (0, 1))), dtype=torch.complex64)
    return _K[b, N, M]

class Net(nn.Module):
    def __init__(self, kind, c=32):
        super().__init__(); self.kind = kind; self.head = nn.Conv2d(6, c, 3, padding=1); self.blocks = nn.ModuleList(nn.Conv2d(c, c, 3, padding=d, dilation=d) for d in DIL); self.mix = nn.ModuleList(nn.Conv2d(c, c, 1) for _ in DIL)
        self.tail = nn.Conv2d(c, 9 if kind == "cat" else 2, 3, padding=1); nn.init.zeros_(self.tail.weight); nn.init.zeros_(self.tail.bias)
        for m in self.mix: nn.init.normal_(m.weight, std=1e-2); nn.init.zeros_(m.bias)
        if kind == "cat":
            with torch.no_grad(): self.tail.bias.copy_(torch.tensor([-3.5, 0, 0, 1.5, 1.5, -1., 0, 0, 0]))
    def forward(self, x):
        h = self.head(x)
        for a, b in zip(self.blocks, self.mix): h = h+b(F.silu(a(h)))
        return self.tail(F.silu(h))
flux = lambda z: torch.sinh((z*3).clamp(-6, 9))                              # mean arm: output -> light in S/N = 1 units

class Data:
    def __init__(self, patch=96, seed=1): self.sf = S.StarField(patch=patch, seed=seed)
    def batch(self, n, plain=False):
        o, t, (s, st, _) = self.sf.scenes(n, plain=plain); q = st[V][2]-self.sf.pad; f = torch.stack([st[0][1], st[1][1]], 1); P = self.sf.P
        return o, t, s, q, f, (q >= 0).all(1) & (q < P).all(1)

def loss_mean(z, t, o):
    e = 0
    for i, b in enumerate((B, V)):                                            # weight: observed noise only, so the best answer is the true mean
        li = (o[:, b]-S.SKY[b]).clamp(min=0); sg = ((S.NOISE[b]+S.NSLOPE[b]*li)/S.NOISE[b]).sqrt()+.2*li/S.NOISE[b]**.5      # + 20% of the local light, or bright stars own the loss
        r = (flux(z[:, i])-t[:, b]/SD[b])/(2*sg); e = e+(r[:, 6:-6, 6:-6]**2).mean()
    return e
def loss_cat(z, s, q, f, inside, smin=1.5):
    from models import catalogue_loss
    k = inside & (f[:, V] > smin*S.SIGMA_DET[V]); c = torch.ones(len(z), 3, *z.shape[-2:]); return catalogue_loss(z, c, s[k], q[k], f[k])
