"""Two cheap checks on the PREVIOUS local network (192 channels, one conditioning channel) with its own simulated tiles.
No training. 1 thread, a few minutes.
 A  where the noise-prediction error lives: pixels that hold a star vs empty pixels, per noise level t.
 B  how much the time label matters: true noise level t, network TOLD t_label. Error of the cleaned image.
Usage: python probe_time.py [n_tiles]   -> out/probe_time.json"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path.home()/"noir_ml/mycode"))
from train_conditional_diffusion import model_from_checkpoint, cosine_alpha_bar
torch.set_num_threads(1); n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
ck = torch.load(Path.home()/"noir_ml/results/twoband/best.pt", map_location="cpu", weights_only=False)
m = model_from_checkpoint(ck); m.load_state_dict(ck.get("ema_state") or ck["model_state"]); m.eval()
D = Path.home()/"noir_ml/global/ml-decon/data/m32_sim_f435w_p128_common"
x = torch.tensor(np.load(D/"val_ideal.npy", mmap_mode="r")[:n].astype("f4")).view(n, 1, 128, 128)
y = torch.tensor(np.load(D/"val_observed.npy", mmap_mode="r")[:n].astype("f4")).view(n, 1, 128, 128)
print(f"domain: ideal std {x.std():.4f} max {x.max():.3f} | observed mean {y.mean():.3f} | occupied {float((x > 1e-6).float().mean()):.4f}")
ab = cosine_alpha_bar(1000); g = torch.Generator().manual_seed(0); eps = torch.randn(x.shape, generator=g); occ = x > 1e-6
near = torch.nn.functional.max_pool2d(occ.float(), 3, 1, 1).bool() & ~occ; far = ~occ & ~near
span = 10.376988; out = dict(n=n, occupied=float(occ.float().mean()), A=[], B=[]); t0 = time.time()
def run(t, lab):
    a = ab[t]
    with torch.no_grad(): e = m(a.sqrt()*x+(1-a).sqrt()*eps, y, torch.full((n,), lab))
    return e, ((1-a)/a).sqrt()*(e-eps)          # x0 error (sign aside)
for t in (0, 1, 4, 10, 25, 50, 100, 188):
    e, d = run(t, t); q = (e-eps)**2; sg = float(((1-ab[t])/ab[t]).sqrt())
    b = occ & (x > .45)                          # brighter than about 8000 flux units
    r = dict(t=t, sigma=sg, sigma_mag=1.0857*span*sg, eps_all=float(q.mean()), eps_occ=float(q[occ].mean()), eps_near=float(q[near].mean()), eps_far=float(q[far].mean()), share_occ=float(q[occ].sum()/q.sum()), x0_mag_bright=float(1.0857*span*d[b].pow(2).mean().sqrt()), n_bright=int(b.sum())); out["A"].append(r)
    print("A "+"  ".join(f"{k} {v:.4g}" for k, v in r.items()), f"[{time.time()-t0:.0f}s]", flush=True)
for t, labs in ((1, (0, 4, 10, 25, 50)), (4, (1, 10, 25)), (10, (1, 5, 25, 50)), (50, (25, 40, 60, 100)), (188, (100, 150, 230))):
    base = run(t, t)[1].pow(2).mean().sqrt()
    for l in labs:
        v = float(run(t, l)[1].pow(2).mean().sqrt()/base); out["B"].append(dict(t=t, label=l, x0_rms_over_correct=v)); print(f"B true t {t:3d}  told {l:3d}  x0 error / correct-label error {v:.3f}", flush=True)
json.dump(out, open(Path(__file__).parent/"out/probe_time.json", "w"), indent=1)
