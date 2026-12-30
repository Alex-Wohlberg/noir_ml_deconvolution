"""simfit.py SEED...: network images and Method E (frozen settings) for the simulated fields with PSF errors -> sim/net_{seed}_{kind}.npy (tile sky removed), sim/cat_{seed}_{kind}.npz"""
import sys; sys.dont_write_bytecode = True; seeds = sys.argv[1:]; sys.argv = sys.argv[:1]; from fit import *; from multiprocessing import get_context; import time, torch, ab_net as A; torch.set_num_threads(1); V, S = M.V, M.S; M.SET["processes"] = 1; H0 = MY/"overnight/2026-12-28_night"; SD = A.S0.SIGMA_DET
def net(obs, n_):
    c = torch.load((MY/f"overnight/sim/cache/ab_{n_}.pt") if n_.startswith("new") else H0/f"nets/{n_}.pt", weights_only=False); n = A.Net(24); n.load_state_dict(c["e"]); n.eval(); o = []
    with torch.no_grad():
        x = A.filters(torch.tensor(obs, dtype=torch.float32)[None])
        for i in range(0, 1024, 256): a, e = max(0, i-24), min(1024, i+280); o.append(A.flux(n(x[:, :, a:e]))[0, :, i-a:i-a+256])
    o = torch.cat(o, 1).numpy(); return np.stack([o[b]*float(SD[b]) for b in (0, 1)])
def desky(f): o = f.copy(); [o.__setitem__((slice(i, i+128), slice(j, j+128)), f[i:i+128, j:j+128]-S.A.sky_stats(f[i:i+128, j:j+128])[0]) for i in range(0, 1024, 128) for j in range(0, 1024, 128)]; return o
if __name__ == "__main__":
    for sd in seeds:
        F = np.load(HERE/f"sim/f{sd}.npz")
        for k in ("exact", "half", "none"):
            g = HERE/f"sim/cat_{sd}_{k}.npz"
            if g.exists(): continue
            obs = F["obs_"+k].astype(float); im = np.mean([net(obs, n) for n in ("new_1", "base_2")], 0).astype(float); im = np.stack([desky(im[b]) for b in (0, 1)]); np.save(HERE/f"sim/net_{sd}_{k}.npy", im); t = time.time()
            c = V.catalogue(obs, im, M.SET["fit"], pool=M.pool); np.savez(g, stamp=M.STAMP, **c); print(sd, k, f"{time.time()-t:.0f} s, stars {len(c['x'])}, added {c['added'].sum()}", flush=True)
