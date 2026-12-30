"""ab_net.py old|new STEPS SEED    does the star list matter for depth? One small network (about 30k weights, one call, not the diffusion
network) is trained twice, on the old and on the new sky, with everything else equal. Output: the average light per pixel in both filters.
Body and filters adapted from overnight/arch/net.py. Scored by ab_score.py on the REAL frame with planted stars."""
import sys, time, math, copy, importlib
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import starfield as S0
SD = torch.tensor(S0.SIGMA_DET); DIL = (1, 1, 2, 3, 4, 2, 1, 1); _P = []
for f in S0.PSFS: q = np.nan_to_num(S0.fits.getdata(HERE.parents[1]/f).astype(float)).squeeze(); _P.append(q/q.sum())
PS2 = [float((q**2).sum()) for q in _P]; _K = {}
def otf(b, N, M):
    if (b, N, M) not in _K: q = np.zeros((N, M)); h, w = _P[b].shape; q[:h, :w] = _P[b]; _K[b, N, M] = torch.tensor(np.fft.rfft2(np.roll(q, (-(h//2), -(w//2)), (0, 1))), dtype=torch.complex64)
    return _K[b, N, M]
def filters(o):
    p = 16; x = F.pad(o, (p,)*4, mode="reflect"); N, M = x.shape[-2:]; out = [S0.encode(o[:, b], S0.NORM[b]["observed"]) for b in (1, 0)]
    for b in (1, 0):
        k = otf(b, N, M); y = x[:, b]-S0.SKY[b]; Y = torch.fft.rfft2(y); m = torch.fft.irfft2(Y*k.conj(), s=(N, M))/(S0.NOISE[b]*PS2[b])**.5; w = torch.fft.irfft2(Y*k.conj()/(k.abs()**2+.02), s=(N, M))/S0.SIGMA_DET[b]
        out += [torch.asinh(m[:, p:-p, p:-p])/3, torch.asinh(w[:, p:-p, p:-p]*3)/3]
    return torch.stack(out, 1)
class Net(nn.Module):
    def __init__(self, c=24):
        super().__init__(); self.head = nn.Conv2d(6, c, 3, padding=1); self.b = nn.ModuleList(nn.Conv2d(c, c, 3, padding=d, dilation=d) for d in DIL); self.m = nn.ModuleList(nn.Conv2d(c, c, 1) for _ in DIL); self.tail = nn.Conv2d(c, 2, 3, padding=1)
        nn.init.zeros_(self.tail.weight); nn.init.zeros_(self.tail.bias)
        for m in self.m: nn.init.normal_(m.weight, std=1e-2); nn.init.zeros_(m.bias)
    def forward(self, x):
        h = self.head(x)
        for a, b in zip(self.b, self.m): h = h+b(F.silu(a(h)))
        return self.tail(F.silu(h))
flux = lambda z: torch.sinh((z*3).clamp(-6, 9))          # S/N = 1 units, order (F435W, F555W)
def loss(z, t, o):
    e = 0
    for b in (0, 1): li = (o[:, b]-S0.SKY[b]).clamp(min=0); sg = ((S0.NOISE[b]+S0.NSLOPE[b]*li)/S0.NOISE[b]).sqrt()+.2*li/S0.NOISE[b]**.5; e = e+(((flux(z[:, b])-t[:, b]/SD[b])/(2*sg))[:, 6:-6, 6:-6]**2).mean()
    return e
if __name__ == "__main__":
    torch.set_num_threads(1); arm, steps, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); S = importlib.import_module({"old": "starfield", "new": "new.starfield", "lvl": "lvl.starfield"}[arm]); f = HERE/f"cache/ab_{arm}_{seed}.pt"
    sim = S.StarField(patch=96, seed=seed); val = [importlib.import_module("new.starfield").StarField(patch=96, seed=999)]; val = [val[0].scenes(4)[:2] for _ in range(8)]; torch.manual_seed(seed); n = Net().to(memory_format=torch.channels_last); ema = copy.deepcopy(n); opt = torch.optim.AdamW(n.parameters(), 1.5e-3, weight_decay=1e-5); k = 0
    if f.exists(): c = torch.load(f, weights_only=False); n.load_state_dict(c["m"]); ema.load_state_dict(c["e"]); opt.load_state_dict(c["o"]); k = c["k"]; sim.gen.manual_seed(seed*7919+k)
    t0 = time.time(); run = []; print(arm, sum(p.numel() for p in n.parameters()), "weights, from step", k, flush=True)
    while k < steps:
        for g in opt.param_groups: g["lr"] = 1.5e-3*min((k+1)/200, .5*(1+math.cos(math.pi*k/steps))+.01)
        o, t, _ = sim.scenes(4); l = loss(n(filters(o)), t, o); opt.zero_grad(set_to_none=True); l.backward(); nn.utils.clip_grad_norm_(n.parameters(), 1.); opt.step(); k += 1; run.append(l.item()); w = min(.998, (1+k)/(10+k))
        with torch.no_grad(): [a.lerp_(b, 1-w) for a, b in zip(ema.parameters(), n.parameters())]
        if k % 250 == 0 or k == steps:
            with torch.no_grad(): v = np.mean([loss(ema(filters(o)), t, o).item() for o, t in val])
            print(f"step {k} train {np.mean(run[-250:]):.4f} loss on NEW sky {v:.4f} {(time.time()-t0)/60:.0f} min", flush=True); torch.save(dict(m=n.state_dict(), e=ema.state_dict(), o=opt.state_dict(), k=k), str(f)+".tmp"); Path(str(f)+".tmp").replace(f)
