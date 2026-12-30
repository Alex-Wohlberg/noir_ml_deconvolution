"""run_ours.py SEED  (third input channel = filter label, 0 for F435W)      present network (cross), F435W, 25-iteration solve, one run on the simulated field (copy of paper_benchmark/run_ours.py)"""
from common import *
import torch, time, solve_lib as L; from starfield import encode, NORM; from red_pnp_deconvolve import TorchNorm; torch.set_num_threads(int(os.environ.get("NT", 3)))
net, ck = L.network("/home/alex/noir_ml/savestates/2026-12-26_cross_avg4/checkpoints_from_vista/ckpt_m32xb_cross/best.pt"); assert ck["cross_band"] == "cross"; seed = int(sys.argv[1]); T = torch.from_numpy
b, v = [np.stack([F["obs"][q][i:i+128, j:j+128] for i, j in TILES])[:, None].astype(float) for q in (0, 1)]; sky = np.full(len(b), float(np.load(H/"cache/sky.npy")))
zb, zv = encode(T(b), NORM[0]["observed"]), encode(T(v), NORM[1]["observed"]); y = torch.cat([zb, zv, torch.zeros_like(zb)], 1); d = (T(b), y, T(sky)[:, None, None, None], TorchNorm(NORM[0]["ideal"])); s = time.time()
r, _, c = L.solve(net, d, "f435w", L.schedule(25, rho_end=100, steps=4), [1000*seed+500+i for i in range(len(b))], verbose=5); np.save(H/f"cache/ours_sim_{seed}.npy", r); print(seed, c, "calls", round(time.time()-s), "s", flush=True)
