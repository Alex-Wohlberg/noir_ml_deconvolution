"""
g2.py NAME STEPS SEED [key=value ...]      second PSF-conditioned design (METHODS.md section 7): look, explain, look again.

A trained first network (`G`, or `blind` for the control) makes a first image x0. x0 is blurred with the TOLD PSF and subtracted
from the observed tile; what is left, in units of its own noise, says which light is still missing or invented. A small network D
sees x0, the residual and the original inputs, and corrects x0. D is not told any PSF number: the PSF enters only through the physics.
 NAME   G2 (base G) or blind2 (base blind, told M32's PSF always); a suffix after "_" names a pilot variant
 keys   passes=1  c=24 (channels of D)  sub=2 (sub-pixel fits)  along=0 (1: the base network is trained too)
        feat=0 (1: D also sees the last hidden maps of the base network)  lr=100 (percent of net.py's learning rate)
Checkpoints nets/NAME_SEED.pt hold base and D and resume. Training as net.py: same loss, batch, bank of random image sets, optimiser.
"""
import copy, math, sys, time
from pathlib import Path
sys.dont_write_bytecode = True; HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent))
from net import *                                                    # variable/: VarField, Batch, inputs, Net, flux, loss, told_batch, nominal, random_set, S, MY
NETS = HERE/"nets"; DIL2 = (1, 1, 2, 3, 2, 1); MAPS = 16

def place(a, dx, dy):
    """light a of each pixel moved by (dx, dy) of a pixel: spread over 3x3 pixels so that any smooth PSF is shifted, exact to second order"""
    w = lambda d: (d*(d-1)/2, 1-d*d, d*(d+1)/2); X, Y = w(dx), w(dy); return sum(torch.roll(a*Y[i+1]*X[j+1], (i, j), (-2, -1)) for i in (-1, 0, 1) for j in (-1, 0, 1))

def explain(light, o, B, pad=16, sub=2):
    """light (n, 2, P, P) in counts, observed o, told Batch B on the grid P+2pad -> what the data still have to say, on the P x P tile:
      e  residual matched-filtered with the told PSF and divided by its own noise: unit variance if `light` is right, 5 = a 5 sigma star missing
      r  residual per pixel over its noise      v  log noise variance relative to the empty sky's
      q  residual sharpened with the told PSF (the same inverse filter as input map 3), in S/N = 1 units: e is smooth, neighbours show here
    Observed = cut(PSF * light) + sky + noise, noise variance = noise + slope x (level above the tile median). The sky is the median of o - PSF*light.
    A star sits anywhere inside its pixel, the image knows only the pixel. `sub` Gauss-Newton steps fit that offset (prior: uniform, variance
    1/12 px^2), otherwise every bright star would leave a false +- pair of residuals."""
    N = o.shape[-1]+2*pad; fy, fx = torch.fft.fftfreq(N)[:, None], torch.fft.rfftfreq(N)[None]; K = B.told*(torch.hypot(fy, fx)[None, None] < B.cut[:, :, None, None]); s = (N, N); ft, inv = torch.fft.rfft2, lambda X: torch.fft.irfft2(X, s=s)
    nv, sl = B.noise[:, :, None, None], B.slope[:, :, None, None]; pd = lambda t: F.pad(t, (pad,)*4, mode="reflect") if pad else t; c = np.s_[:, :, pad:N-pad, pad:N-pad]; med = lambda t: t.flatten(2).median(2).values[:, :, None, None]
    x, a = pd(o-med(o)), pd(light); power = lambda T: ft(inv(T)**2).conj(); dx = dy = torch.zeros_like(a)
    if sub: T = [-2j*math.pi*f*K for f in (fx, fy)]; T2 = [power(t) for t in T]; A = a.clamp(min=0); near = 9*F.avg_pool2d(A, 3, 1, 1)
    for i in range(sub+1):
        m = inv(ft(place(a, dx, dy) if i else a)*K); r = x-m; sky = med(r[c]); r = r-sky; w = torch.maximum(nv+sl*(m+sky), .4*nv); Rw, Iw = ft(r/w), ft(1/w)
        if i < sub: dx, dy = [(d+(A*inv(Rw*t.conj())-12*d)/(A*near*inv(Iw*t2).clamp(min=0)+12)).clamp(-.5, .5) for d, t, t2 in zip((dx, dy), T, T2)]
    e = inv(Rw*K.conj())/inv(Iw*power(K)).clamp(min=1e-12).sqrt(); q = inv(ft(r)*K.conj()/(K.abs()**2+.02))/B.one[:, :, None, None]; return e[c], (r/w.sqrt())[c], torch.log(w/nv)[c], q[c]

class Step(nn.Module):
    """D: the correction, zero at the start"""
    def __init__(s, c=24, more=0):
        super().__init__(); s.head = nn.Conv2d(MAPS+more, c, 3, padding=1); s.b = nn.ModuleList(nn.Conv2d(c, c, 3, padding=d, dilation=d) for d in DIL2); s.m = nn.ModuleList(nn.Conv2d(c, c, 1) for _ in DIL2); s.tail = nn.Conv2d(c, 2, 3, padding=1)
        nn.init.zeros_(s.tail.weight); nn.init.zeros_(s.tail.bias); [(nn.init.normal_(m.weight, std=1e-2), nn.init.zeros_(m.bias)) for m in s.m]
    def forward(s, q):
        h = s.head(q)
        for a, b in zip(s.b, s.m): h = h+b(F.silu(a(h)))
        return s.tail(F.silu(h))

class Net2(nn.Module):
    """called as net(o, B): observed counts and what is told about the image set. Returns the network image z, light = flux(z) x B.one, as Net does."""
    def __init__(s, base, passes=1, c=24, sub=2, along=0, feat=0, lr=100):
        super().__init__(); s.base, s.d, s.passes, s.sub, s.along, s.feat = base, Step(c, feat*base.tail.in_channels), passes, sub, along, feat; base.requires_grad_(bool(along))
    def forward(s, o, B, pad=16, trace=False):
        x, d = inputs(o, B, pad=pad); x = x.contiguous(memory_format=torch.channels_last)
        with torch.set_grad_enabled(bool(s.along) and torch.is_grad_enabled()): h = []; hook = s.base.tail.register_forward_pre_hook(lambda m, a: h.append(a[0])); z = s.base(x, d); hook.remove()
        out = [z]; h = h if s.feat else []
        for _ in range(s.passes):
            with torch.no_grad(): e, r, v, q = explain(flux(z)*B.one[:, :, None, None], o, B, pad, s.sub)
            z = z+s.d(torch.cat([x, z, torch.asinh(e)/3, torch.asinh(r)/3, torch.asinh(q*3)/3, v/3, *h], 1).contiguous(memory_format=torch.channels_last)); out.append(z)
        return out if trace else z

BASE = dict(G2="G", blind2="blind"); arm_of = lambda name: name.split("_")[0]
def base_net(a):
    """first network with its averaged weights, from variable/nets (read only)"""
    c = torch.load(HERE.parent/f"nets/{a}_1.pt", weights_only=False); assert c["k"] == 12000; n = Net(a == "G"); n.load_state_dict(c["e"]); return n
def load2(name, seed=2, steps=None):
    c = torch.load(NETS/f"{name}_{seed}.pt", weights_only=False); assert steps is None or c["k"] == c["steps"] == steps, f"{name} is at step {c['k']} of {steps or c['steps']}"
    n = Net2(Net(BASE[arm_of(name)] == "G"), **c["cfg"]); n.load_state_dict(c["e"]); return n.eval()

class Source:
    """batches: 4 scenes of random image sets, each with random density and brightness, drawn as in net.py"""
    def __init__(s, arm, seed, bank_seed, sets): s.arm, s.sim, s.pick, s.n = arm, VarField(seed=seed), torch.Generator().manual_seed(seed), sets; rng = np.random.default_rng(bank_seed); s.bank = Batch([random_set(rng) for _ in range(sets)], 128); s.blind = Batch([nominal()], 128)
    def reseed(s, k): s.sim.gen.manual_seed(k); s.pick.manual_seed(k)
    def __call__(s):
        B = s.bank.pick(torch.randint(0, s.n, (4,), generator=s.pick)); r = torch.rand(2, 4, generator=s.pick); o, t, _ = s.sim.fields(B, density=torch.exp(math.log(.45)+r[0]*math.log(1/.45)), bright=r[1]*1.-.5); return o, t, B, told_batch(s.arm, B, s.blind)
VAL = (31_230, 31_231, 60, 24)                                           # field seed, image-set seed, image sets, batches: never used by G, blind or any scorer
@torch.no_grad()
def validate(n, val): return np.array([[loss(z, t, o, B, T.one).item() for z in n(o, T, trace=True)] for o, t, B, T in val])      # rows: batches; columns: after the base, after each pass

if __name__ == "__main__":
    torch.set_num_threads(1); name, steps, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); cfg = dict(passes=1, c=24, sub=2, along=0, feat=0, lr=100); cfg.update({k: int(v) for k, v in (a.split("=") for a in sys.argv[4:] if a != "time")}); arm = arm_of(name); NETS.mkdir(exist_ok=True); f = NETS/f"{name}_{seed}.pt"
    base = {"G2": "G", "blind2": "blind"}[arm]; src = Source(base, seed, 1000, 400); vs = Source(base, VAL[0], VAL[1], VAL[2]); val = [vs() for _ in range(VAL[3])]
    torch.manual_seed(seed); n = Net2(base_net(base), **cfg).to(memory_format=torch.channels_last); ema = copy.deepcopy(n); P = [p for p in n.parameters() if p.requires_grad]; opt = torch.optim.AdamW(P, 1.5e-3, weight_decay=1e-5); k = 0
    if f.exists(): c = torch.load(f, weights_only=False); assert c["cfg"] == cfg and c["steps"] == steps, "another setting under this name"; n.load_state_dict(c["m"]); ema.load_state_dict(c["e"]); opt.load_state_dict(c["o"]); k = c["k"]; src.reseed(seed*7919+k)
    t0 = time.time(); run = []; k0 = k; stop = k+30 if "time" in sys.argv else steps; lr = 1.5e-3*(.3 if cfg["along"] else 1)*cfg["lr"]/100; print(name, cfg, sum(p.numel() for p in P), "trained weights, from step", k, "validation loss base, pass 1..:", validate(ema, val).mean(0).round(4), flush=True)
    while k < stop:
        for g in opt.param_groups: g["lr"] = lr*min((k+1)/200, .5*(1+math.cos(math.pi*k/steps))+.01)
        o, t, B, T = src(); l = loss(n(o, T), t, o, B, T.one); opt.zero_grad(set_to_none=True); l.backward(); nn.utils.clip_grad_norm_(P, 1.); opt.step(); k += 1; run.append(l.item()); w = min(.998, (1+k)/(10+k))
        with torch.no_grad(): [a.lerp_(b, 1-w) for a, b in zip(ema.parameters(), n.parameters())]
        if "time" not in sys.argv and (k % 250 == 0 or k == steps):
            W = validate(ema, val); D = (W[:, -1]-W[:, 0]); print(f"step {k} train {np.mean(run[-250:]):.4f} val {W.mean(0).round(4)} gain {D.mean():+.4f} +- {D.std()/len(D)**.5:.4f} {(time.time()-t0)/60:.0f} min", flush=True); torch.save(dict(m=n.state_dict(), e=ema.state_dict(), o=opt.state_dict(), k=k, steps=steps, cfg=cfg, name=name, val=W), str(f)+".tmp"); Path(str(f)+".tmp").replace(f)
    if "time" in sys.argv: print(f"{(time.time()-t0)/(k-k0):.2f} s per step, finite {np.isfinite(run).all()}")
