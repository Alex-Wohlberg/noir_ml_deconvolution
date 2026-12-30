"""run_ours.py sim SEED | real SEED     the present network (cross), F555W, 25-iteration solve, one run"""
from common import *
import torch, json, time, importlib.util
import solve_lib as L; from starfield import encode, NORM; from red_pnp_deconvolve import TorchNorm
CK = "/home/alex/noir_ml/savestates/2026-12-26_cross_avg4/checkpoints_from_vista/ckpt_m32xb_cross/best.pt"
net, ck = L.network(CK); print({k: ck.get(k) for k in ("cross_band", "step")}); w, seed = sys.argv[1], int(sys.argv[2]); T = torch.from_numpy
if w == "sim":
    b, a = [np.stack([F["obs"][q][i:i+128, j:j+128] for i, j in TILES])[:, None].astype(float) for q in (1, 0)]; sky = np.full(len(b), float(np.load(H/"cache/sky.npy")))
else:
    t = [0, 11, 33, 96, 103, 143, 170, 221]; q = L.data(ck, "_ast2", "f555w", t); b, sky = q[0].numpy(), q[2].numpy().ravel(); a = L.data(ck, "_ast2", "f435w", t)[0].numpy()
zv, za = encode(T(b), NORM[1]["observed"]), encode(T(a), NORM[0]["observed"]); y = torch.cat([zv, za, torch.ones_like(zv)], 1); d = (T(b), y, T(sky)[:, None, None, None], TorchNorm(NORM[1]["ideal"]))
out = H/f"cache/ours_{w}_{seed}.npy"; s = time.time()
r, _, c = L.solve(net, d, "f555w", L.schedule(25, rho_end=100, steps=4), [1000*seed+i for i in range(len(b))], verbose=5); np.save(out, r); print(w, seed, c, "calls", round(time.time()-s), "s", flush=True)
