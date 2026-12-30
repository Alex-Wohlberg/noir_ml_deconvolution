"""
train_crossband.py

Trains the two-band deconvolution prior on endless simulated M32 fields
(starfield.py). Two arms, identical except for one thing:

  --arm cross   the network sees its own observed tile AND the other band's
  --arm solo    the other band is always blank (the control)

solo minus the old checkpoint = what the better simulation bought;
cross minus solo = what the second band bought.

Differences from train_conditional_diffusion.py: new stars every step instead of
one fixed field; 80% of the noise levels fall at t <= 250, because the solver
never goes above 188; learning rate decays to zero; it can be resumed (rerun the
same command). The network body is unchanged, so depth gained is not "more
parameters".

  python train_crossband.py --arm cross --out DIR            train, or resume
  python train_crossband.py --arm cross --out DIR --sanity   memorise one batch (PASS/FAIL)
"""
import argparse, math, os, time
from pathlib import Path
import torch
import torch.nn.functional as F
import starfield as S
from train_conditional_diffusion import build_model, cosine_alpha_bar, parse_dilations

GRID = (4, 20, 50, 100, 188)          # noise levels the solver visits

def noisy(x, ab, t, eps): a = ab[t][:, None, None, None]; return a.sqrt()*x+(1-a).sqrt()*eps

def draw_t(n, a, T, dev):
    low = torch.rand(n, device=dev) < a.focus_frac
    return torch.where(low, torch.randint(0, a.t_focus, (n,), device=dev), torch.randint(a.t_focus, T, (n,), device=dev))

def loss_fn(model, x, c, ab, a):
    n = len(x); t = draw_t(n, a, len(ab), x.device); eps = torch.randn_like(x)
    clean = torch.rand(n, device=x.device) < a.identity_frac            # noise-free rows: teach it to leave a finished image alone
    t = torch.where(clean, torch.randint(0, 100, (n,), device=x.device), t); eps = eps*(~clean)[:, None, None, None]
    return F.mse_loss(model(noisy(x, ab, t, eps), c, t), eps)

@torch.no_grad()
def validate(model, val, ab):
    """Mean loss per noise level and band; then again with the other band blank, and from a wrong field."""
    x, c, eps, band = val; out = {}
    for name in ("as trained", "other blank", "other wrong"):
        d = c.clone()
        if name == "other blank": d[:, 1] = 0
        if name == "other wrong": d[:, 1] = torch.cat([d[band == b, 1].roll(1, 0) for b in (0, 1)])      # rows are ordered by band
        r = []
        for t in GRID:
            tt = torch.full((len(x),), t, device=x.device); p = torch.cat([model(noisy(x[i:i+32], ab, tt[i:i+32], eps[i:i+32]), d[i:i+32], tt[i:i+32]) for i in range(0, len(x), 32)])
            e = ((p-eps)**2).mean((1, 2, 3)); r.append([e[band == b].mean().item() for b in (0, 1)])
        out[name] = r
    return out

def main():
    p = argparse.ArgumentParser(); p.add_argument("--arm", choices=["cross", "solo"], required=True); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=110_000); p.add_argument("--batch", type=int, default=32); p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--channels", type=int, default=192); p.add_argument("--dilations", default="1,2,3,4,6,8,6,4,3,2,1")
    p.add_argument("--t-focus", type=int, default=250); p.add_argument("--focus-frac", type=float, default=.8); p.add_argument("--identity-frac", type=float, default=.1)
    p.add_argument("--ema", type=float, default=.9995); p.add_argument("--val-every", type=int, default=2500); p.add_argument("--save-every", type=int, default=500); p.add_argument("--val-scenes", type=int, default=64)
    p.add_argument("--patch", type=int, default=128); p.add_argument("--seed", type=int, default=1); p.add_argument("--sanity", action="store_true"); p.add_argument("--sanity-steps", type=int, default=3000)
    a = p.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.set_float32_matmul_precision("high"); torch.backends.cudnn.benchmark = True; torch.manual_seed(a.seed)
    dil = parse_dilations(a.dilations); drop = 1. if a.arm == "solo" else .15; ab = cosine_alpha_bar(1000).to(dev)
    model = build_model("flat", channels=a.channels, dilations=dil, norm="none", cond_channels=3).to(dev); opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-5)
    print(f"[setup] {a.arm}, {dev}, {sum(q.numel() for q in model.parameters())/1e6:.2f}M parameters, receptive field {model.receptive_field(dil)} px, {a.steps} steps of {a.batch}", flush=True)
    sim = S.StarField(device=dev, patch=a.patch, seed=a.seed)
    if a.sanity:
        x, c, _, _ = sim.batch(8, drop); eps = torch.randn_like(x); opt.param_groups[0]["lr"] = 3e-4; L = []
        for k in range(a.sanity_steps):
            t = draw_t(len(x), a, 1000, dev); e = torch.randn_like(x); l = F.mse_loss(model(noisy(x, ab, t, e), c, t), e); opt.zero_grad(set_to_none=True); l.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step(); L.append(l.item())
            if (k+1) % 100 == 0:
                with torch.no_grad(): v = [F.mse_loss(model(noisy(x, ab, torch.full((len(x),), t0, device=dev), eps), c, torch.full((len(x),), t0, device=dev)), eps).item() for t0 in GRID]
                print(f"  step {k+1:5d}  train {sum(L[-100:])/100:.4f}  fixed noise, t={GRID}: "+" ".join(f"{q:.4f}" for q in v), flush=True)
        ok = v[-1] < .04 and v[2] < .2; print(f"[sanity] {'PASS' if ok else 'FAIL'}: t=188 {v[-1]:.4f} (needs < 0.04), t=50 {v[2]:.4f} (needs < 0.2); 1.0 = has learned nothing"); return
    a.out.mkdir(parents=True, exist_ok=True); last = a.out/"last.pt"; ema = {k: v.detach().clone() for k, v in model.state_dict().items()}; step, best = 0, math.inf
    if last.exists():
        ck = torch.load(last, map_location=dev, weights_only=False)
        if ck["cross_band"] != a.arm: raise SystemExit(f"{last} is a {ck['cross_band']} run; use another --out")
        diff = {k: (ck["args"].get(k), str(v)) for k, v in vars(a).items() if k not in ("out", "sanity", "sanity_steps", "save_every", "val_every") and ck["args"].get(k) != str(v)}
        if diff: raise SystemExit(f"{last} was trained with different settings {diff}; use another --out")
        model.load_state_dict(ck["model_state"]); ema = ck["ema_state"]; opt.load_state_dict(ck["optimizer_state"]); step, best = ck["step"], ck["best"]; sim.gen.manual_seed(a.seed+7919*step+1); torch.manual_seed(a.seed+step)
        print(f"[resume] from step {step}, best {best:.5f}", flush=True)
    vs = S.StarField(device=dev, patch=a.patch, seed=987654); x, c, _, band = vs.batch(2*a.val_scenes, 1. if a.arm == "solo" else 0.); val = (x, c, torch.randn(x.shape, generator=torch.Generator().manual_seed(5)).to(dev), band)
    shadow = build_model("flat", channels=a.channels, dilations=dil, norm="none", cond_channels=3).to(dev).eval()
    def save(name):
        ck = dict(step=step, epoch=step, best=best, model_state=model.state_dict(), ema_state=ema, optimizer_state=opt.state_dict(), dataset_norm=S.NORM[0], dataset_norms=S.NORM, data_dirs=["starfield:f435w", "starfield:f555w"], cross_band=a.arm,
                  arch=dict(kind="flat", channels=a.channels, dilations=list(dil), t_dim=128, in_channels=4, norm="none"), diffusion=dict(timesteps=1000, schedule="cosine"), p_uncond=0., identity_frac=a.identity_frac, args={k: str(v) for k, v in vars(a).items()})
        torch.save(ck, a.out/(name+".tmp")); os.replace(a.out/(name+".tmp"), a.out/name)
    t0, s0, run = time.time(), step, []
    while step < a.steps:
        for g in opt.param_groups: g["lr"] = a.lr*min((step+1)/1000, .5*(1+math.cos(math.pi*step/a.steps)))
        with torch.no_grad(): x, c, _, _ = sim.batch(a.batch, drop)
        l = loss_fn(model, x, c, ab, a); opt.zero_grad(set_to_none=True); l.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step(); step += 1; run.append(l.detach())
        d = min(a.ema, (1+step)/(10+step))
        with torch.no_grad(): torch._foreach_lerp_(list(ema.values()), list(model.state_dict().values()), 1-d)
        if step % 100 == 0:
            m = torch.stack(run).mean().item(); run = []
            if not math.isfinite(m): raise SystemExit(f"loss is {m} at step {step}; last.pt is still the previous good state")
            if step % 500 == 0: print(f"step {step:6d}  loss {m:.5f}  {(time.time()-t0)/(step-s0):.3f} s/step  {(a.steps-step)*(time.time()-t0)/(step-s0)/3600:.1f} h left", flush=True)
        if step % a.val_every == 0 or step == a.steps:
            shadow.load_state_dict(ema); r = validate(shadow, val, ab); score = sum(map(sum, r["as trained"]))/(2*len(GRID))
            print(f"  [val {step}] t = {GRID}, F435W/F555W", flush=True)
            for k, v in r.items(): print(f"    {k:12s} "+"  ".join(f"{p:.4f}/{q:.4f}" for p, q in v), flush=True)
            if score < best: best = score; save("best.pt"); print(f"    new best {best:.5f}", flush=True)
        if step % a.save_every == 0 or step == a.steps: save("last.pt")
    print(f"[done] best {best:.5f}", flush=True)

if __name__ == "__main__": main()
