"""train.py KIND SEED STEPS [THREADS] - trains one small network; resumes from its last checkpoint."""
import sys, time, math, torch, copy
import net as M
kind, seed, steps, th = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 2
torch.set_num_threads(th); torch.manual_seed(seed); f = M.H/f"overnight/arch_v2/ck_{kind}_{seed}.pt"; n = M.Net(kind); n = n.to(memory_format=torch.channels_last); opt = torch.optim.AdamW(n.parameters(), 1e-3, weight_decay=1e-5); ema = copy.deepcopy(n); d = M.Data(seed=300+seed); k, used, run = 0, 0., []
if not f.exists(): c = torch.load(M.H/f"overnight/arch/ck_{kind}_{seed}.pt", weights_only=False); n.load_state_dict(c["e"]); ema.load_state_dict(c["e"]); print("starts from the old-sky network at step", c["k"], flush=True)
if f.exists(): c = torch.load(f, weights_only=False); n.load_state_dict(c["m"]); ema.load_state_dict(c["e"]); opt.load_state_dict(c["o"]); k, used = c["k"], c["used"]; d.sf.gen.manual_seed(seed*7919+k)
vd = M.Data(seed=999); torch.manual_seed(5); val = [vd.batch(4) for _ in range(6)]; torch.manual_seed(seed+k)
def L(m, b): o, t, s, q, fl, ins = b; z = m(M.filters(o).to(memory_format=torch.channels_last)); return M.loss_cat(z, s, q, fl, ins) if kind == "cat" else M.loss_mean(z, t, o)
print(f"{kind} seed {seed}: {sum(p.numel() for p in n.parameters())} parameters, from step {k}", flush=True); t0 = time.time()
while k < steps:
    p = k/steps
    for g in opt.param_groups: g["lr"] = 1e-3*min((k+1)/200, .5*(1+math.cos(math.pi*min(p, 1)))+.01)
    l = L(n, d.batch(4)); opt.zero_grad(set_to_none=True); l.backward(); torch.nn.utils.clip_grad_norm_(n.parameters(), 1.); opt.step(); k += 1; run.append(l.item()); w = min(.998, (1+k)/(10+k))
    with torch.no_grad(): [a.lerp_(b, 1-w) for a, b in zip(ema.parameters(), n.parameters())]
    if not math.isfinite(run[-1]): raise SystemExit(f"loss {run[-1]} at step {k}")
    if k % 250 == 0:
        with torch.no_grad(): v = sum(L(ema, b).item() for b in val)/len(val)
        print(f"step {k} train {sum(run[-250:])/250:.4f} val {v:.4f} {(time.time()-t0)/60:.0f} min", flush=True); torch.save(dict(m=n.state_dict(), e=ema.state_dict(), o=opt.state_dict(), k=k, used=used+time.time()-t0, kind=kind), f)
torch.save(dict(m=n.state_dict(), e=ema.state_dict(), o=opt.state_dict(), k=k, used=used+time.time()-t0, kind=kind), f); print("DONE", k, flush=True)
