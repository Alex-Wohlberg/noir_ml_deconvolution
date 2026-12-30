"""nets.py base|wide|b3 STEPS SEED [time]    two variants of overnight/sim/ab_net.py, all else equal (sky, steps, seed, loss, validation):
base = the present network, for more trainings of full length;  wide = 48 channels instead of 24;  b3 = the F435W part of the loss counts 3 times (weights 1.5 / 0.5, so the total stays comparable)."""
import sys, time, math, copy, importlib; from pathlib import Path
import numpy as np, torch, torch.nn as nn
H = Path(__file__).resolve().parent; SIM = H.parents[0]/"sim"; sys.path[:0] = [str(SIM), str(H.parents[1])]; sys.dont_write_bytecode = True
import ab_net as M; S0 = M.S0
WIDTH = {"wide": 48, "b3": 24, "base": 24}; WT = {"wide": (1., 1.), "b3": (1.5, .5), "base": (1., 1.)}
def loss(z, t, o, w):
    e = 0
    for b in (0, 1): li = (o[:, b]-S0.SKY[b]).clamp(min=0); sg = ((S0.NOISE[b]+S0.NSLOPE[b]*li)/S0.NOISE[b]).sqrt()+.2*li/S0.NOISE[b]**.5; e = e+w[b]*(((M.flux(z[:, b])-t[:, b]/M.SD[b])/(2*sg))[:, 6:-6, 6:-6]**2).mean()
    return e
if __name__ == "__main__":
    arm, steps, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); w = WT[arm]; torch.set_num_threads(2 if arm == "wide" else 1); S = importlib.import_module("new.starfield"); f = H/f"nets/{arm}_{seed}.pt"
    sim = S.StarField(patch=96, seed=seed); val = S.StarField(patch=96, seed=999); val = [val.scenes(4)[:2] for _ in range(8)]; torch.manual_seed(seed); n = M.Net(WIDTH[arm]).to(memory_format=torch.channels_last); ema = copy.deepcopy(n); opt = torch.optim.AdamW(n.parameters(), 1.5e-3, weight_decay=1e-5); k = 0
    if f.exists(): c = torch.load(f, weights_only=False); n.load_state_dict(c["m"]); ema.load_state_dict(c["e"]); opt.load_state_dict(c["o"]); k = c["k"]; sim.gen.manual_seed(seed*7919+k)
    t0 = time.time(); run = []; stop = 40 if "time" in sys.argv else steps; print(arm, sum(p.numel() for p in n.parameters()), "weights, from step", k, flush=True)
    while k < stop:
        for g in opt.param_groups: g["lr"] = 1.5e-3*min((k+1)/200, .5*(1+math.cos(math.pi*k/steps))+.01)
        o, t, _ = sim.scenes(4); l = loss(n(M.filters(o)), t, o, w); opt.zero_grad(set_to_none=True); l.backward(); nn.utils.clip_grad_norm_(n.parameters(), 1.); opt.step(); k += 1; run.append(l.item()); q = min(.998, (1+k)/(10+k))
        with torch.no_grad(): [a.lerp_(b, 1-q) for a, b in zip(ema.parameters(), n.parameters())]
        if "time" in sys.argv: continue
        if k % 250 == 0 or k == steps:
            with torch.no_grad(): v = [np.mean([loss(ema(M.filters(o)), t, o, u).item() for o, t in val]) for u in ((1, 0), (0, 1))]
            print(f"step {k} train {np.mean(run[-250:]):.4f} val F435W {v[0]:.4f} F555W {v[1]:.4f} sum {sum(v):.4f} {(time.time()-t0)/60:.0f} min", flush=True); torch.save(dict(m=n.state_dict(), e=ema.state_dict(), o=opt.state_dict(), k=k), str(f)+".tmp"); Path(str(f)+".tmp").replace(f)
    if "time" in sys.argv: print(f"{(time.time()-t0)/40:.2f} s per step, {steps} steps = {(time.time()-t0)/40*steps/3600:.1f} h", "loss finite", np.isfinite(run).all())
