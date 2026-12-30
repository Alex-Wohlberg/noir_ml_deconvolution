"""net.py ARM STEPS SEED [time]   small one-pass networks of the variable-PSF test (RULES.md). Arms: G, P, blind, s075, s130. Resumes from its checkpoint."""
import copy, math, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from varfield import *
DIL = (1, 1, 2, 3, 4, 2, 1, 1); NUM = 20
class Net(nn.Module):
    def __init__(s, film, c=24):
        super().__init__(); s.head = nn.Conv2d(6, c, 3, padding=1); s.b = nn.ModuleList(nn.Conv2d(c, c, 3, padding=d, dilation=d) for d in DIL); s.m = nn.ModuleList(nn.Conv2d(c, c, 1) for _ in DIL); s.tail = nn.Conv2d(c, 2, 3, padding=1)
        nn.init.zeros_(s.tail.weight); nn.init.zeros_(s.tail.bias); [(nn.init.normal_(m.weight, std=1e-2), nn.init.zeros_(m.bias)) for m in s.m]
        s.film = nn.Sequential(nn.Linear(NUM, 48), nn.SiLU(), nn.Linear(48, 2*c*len(DIL))) if film else None
        if film: nn.init.zeros_(s.film[2].weight); nn.init.zeros_(s.film[2].bias)
    def forward(s, x, d):
        h = s.head(x); f = s.film(d).view(len(x), len(DIL), 2, -1, 1, 1) if s.film else None
        for i, (a, b) in enumerate(zip(s.b, s.m)):
            q = a(h)
            if f is not None: q = q*(1+f[:, i, 0])+f[:, i, 1]
            h = h+b(F.silu(q))
        return s.tail(F.silu(h))
flux = lambda z: torch.sinh((z*3).clamp(-6, 9))                  # S/N = 1 units, order F435W, F555W
def loss(z, t, o, B, one):
    """squared error of the light per pixel over its Poisson error; `one` = unit of the network's output"""
    li = (o-o.flatten(2).median(2).values[:, :, None, None]).clamp(min=0); nv, sl = B.noise[:, :, None, None], B.slope[:, :, None, None]; sg = ((nv+sl*li)/nv).sqrt()+.2*li/nv.sqrt()
    return ((((flux(z)-t/one[:, :, None, None])/(2*sg))[:, :, 6:-6, 6:-6])**2).mean((0, 2, 3)).sum()
def nominal(size=1.): return ImageSet([warp(m32_psf(b), size) for b in (0, 1)])
def told_batch(arm, B, blind):
    """blind: same noise numbers, but M32's PSF"""
    if arm != "blind": return B
    q = object.__new__(Batch); q.__dict__.update(B.__dict__); n = len(B.noise); q.told = blind.told.expand(n, -1, -1, -1); q.ps2 = blind.ps2.expand(n, -1); q.num = blind.num.expand(n, -1, -1); return q
if __name__ == "__main__":
    torch.set_num_threads(1); arm, steps, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); f = H/f"nets/{arm}_{seed}.pt"; f.parent.mkdir(exist_ok=True); N = 128; rnd = arm in ("G", "P", "blind")
    rng = np.random.default_rng(1000); bank = Batch([random_set(rng) for _ in range(400)], N) if rnd else Batch([nominal({"s075": .75, "s130": 1.3}[arm])], N); blind = Batch([nominal()], N)
    sim = VarField(seed=seed); pick = torch.Generator().manual_seed(seed); torch.manual_seed(seed); n = Net(arm == "G").to(memory_format=torch.channels_last); ema = copy.deepcopy(n); opt = torch.optim.AdamW(n.parameters(), 1.5e-3, weight_decay=1e-5); k = 0
    def batch(sim, pick):
        if not rnd: B = bank.pick(torch.zeros(4, dtype=torch.long)); o, t, _ = sim.fields(B)
        else: B = bank.pick(torch.randint(0, 400, (4,), generator=pick)); r = torch.rand(2, 4, generator=pick); o, t, _ = sim.fields(B, density=torch.exp(math.log(.45)+r[0]*math.log(1/.45)), bright=r[1]*1.-.5)
        T = told_batch(arm, B, blind); return inputs(o, T), t, o, B, T.one
    vs, vp = VarField(seed=999), torch.Generator().manual_seed(999); val = [batch(vs, vp) for _ in range(12)]
    if f.exists(): c = torch.load(f, weights_only=False); n.load_state_dict(c["m"]); ema.load_state_dict(c["e"]); opt.load_state_dict(c["o"]); k = c["k"]; sim.gen.manual_seed(seed*7919+k); pick.manual_seed(seed*7919+k)
    t0 = time.time(); run = []; k0 = k; stop = k+30 if "time" in sys.argv else steps; print(arm, sum(p.numel() for p in n.parameters()), "weights, from step", k, flush=True)
    while k < stop:
        for g in opt.param_groups: g["lr"] = 1.5e-3*min((k+1)/200, .5*(1+math.cos(math.pi*k/steps))+.01)
        (x, d), t, o, B, one = batch(sim, pick); l = loss(n(x, d), t, o, B, one); opt.zero_grad(set_to_none=True); l.backward(); nn.utils.clip_grad_norm_(n.parameters(), 1.); opt.step(); k += 1; run.append(l.item()); w = min(.998, (1+k)/(10+k))
        with torch.no_grad(): [a.lerp_(b, 1-w) for a, b in zip(ema.parameters(), n.parameters())]
        if "time" not in sys.argv and (k % 250 == 0 or k == steps):
            with torch.no_grad(): v = np.mean([loss(ema(*x), t, o, B, one).item() for x, t, o, B, one in val])
            print(f"step {k} train {np.mean(run[-250:]):.4f} val {v:.4f} {(time.time()-t0)/60:.0f} min", flush=True); torch.save(dict(m=n.state_dict(), e=ema.state_dict(), o=opt.state_dict(), k=k, arm=arm), str(f)+".tmp"); Path(str(f)+".tmp").replace(f)
    if "time" in sys.argv: print(f"{(time.time()-t0)/(k-k0):.2f} s per step, finite {np.isfinite(run).all()}")
