"""simmake.py: simulated M32 fields (1024 px, seeds never used) that contain the PSF errors measured on the real frame. Star list, noise, sky and faint light: starfield.py as paper_benchmark/make_field.py.
The stars' images are then moved from the simulator's PSF to a TRUE PSF:  exact = the PSF Method E is told (2-D correction, trail interpolated in brightness, local filter offset);
half = exact + the difference that two halves of the PSF stars show, i.e. a correction as wrong as ours may be;   none = the simulator's own PSF, no error at all (then Method E's frozen correction is wrong by its full size).
Writes sim/f{seed}.npz: x, y (pixel-centre units), v, b, obs_exact, obs_half, obs_none (network units)."""
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.dont_write_bytecode = True; MY = "/home/alex/noir_ml/mycode"; E2 = MY+"/overnight/2026-12-29_night/evidence2"; sys.path[:0] = [MY, E2]; os.chdir(MY)
import numpy as np, torch, importlib.util; from pathlib import Path; import evidence as V; from scipy import fft as sf; torch.set_num_threads(1); HERE = Path(MY)/"overnight/2026-12-29_night/confirm"; M = Path(MY); P, PAD = 1024, 32
src = open(E2+"/trail.py").read(); g = {"__file__": E2+"/trail.py", "__name__": "trail"}; exec(src[:src.index("rng = ")], g); h = np.random.default_rng(0).permutation(len(g["s"])) % 2; oA, oB = g["make"](np.flatnonzero(h == 0)), g["make"](np.flatnonzero(h == 1)); MID = g["MID"]
DA = np.load(E2+"/psf2d_real_A.npz")["D"]-np.load(E2+"/psf2d_real_all.npz")["D"]; HALF = np.stack([DA]*10)
for c, m in enumerate(MID): HALF[c][:, 16:47, 16:47] += (g["image"](oA, m)-g["image"](oB, m))/2
BASE = np.stack(V.PSF); EX = V.psfs("psf2d_trail.npz"); pk = BASE.max((1, 2)); print("half-sample error, largest pixel in % of peak, F435W F555W, by class:", (100*abs(HALF).max((2, 3))/pk).round(2).tolist()); print("whole correction:", (100*abs(EX-BASE).max((2, 3))/pk).round(2).tolist(), flush=True)
REG = V.regmap("registration.npz")
def field(seed):
    sp = importlib.util.spec_from_file_location("sf2", M/"overnight/retrain/starfield.py"); S = importlib.util.module_from_spec(sp); sp.loader.exec_module(S); S.HERE = M/"overnight/sim/new"; L = S.HERE/"m32_starlist_v2.npy"
    small = S.StarField(stars=L, seed=7); sc = S.StarField.scenes; S.StarField.scenes = lambda self, n, **k: (torch.zeros(1, 2, 4, 4), None, None); big = S.StarField(stars=L, seed=seed, patch=P, pad=PAD); S.StarField.scenes = sc; big.ped = small.ped
    got = []; sp0 = big._splat; big._splat = lambda i, w, n: (got.append(i.clone()) if n == big.fm**2 else None, sp0(i, w, n))[1]; o, tr, (s, st, mag) = big.scenes(1, plain=True); f = got[1].numpy(); return o[0].numpy().astype(float), (f % big.fm)/4-PAD, (f//big.fm)/4-PAD, mag[:, 1].numpy().astype(float), mag[:, 0].numpy().astype(float), st[0][1].numpy().astype(float), st[1][1].numpy().astype(float)
def render(b, x, y, f, ker, w, dx=None, dy=None):
    """stars x, y (on the simulator's quarter-pixel grid) with light f, moved by the small dx, dy (first order in the shift); kernel sum_c w[c] ker[c] (63 px stamps, centre 31)"""
    m = P+2*PAD; F = 4; M_ = m*F; u, v = np.fft.fftfreq(m)[:, None], np.fft.rfftfreq(m)[None]; tot = 0; i = np.rint((y+PAD)*F).astype(int) % M_*M_+np.rint((x+PAD)*F).astype(int) % M_; h = m//2
    def ft(g): z = sf.rfft2(np.bincount(i[k], g[k], M_*M_).reshape(M_, M_).astype(np.float32)); return np.concatenate([z[:h, :h+1], z[-h:, :h+1]])
    for c in range(len(ker)):
        k = w[c] > 0
        if not k.any(): continue
        q = np.zeros((m, m)); q[:63, :63] = ker[c]; K = np.fft.rfft2(np.roll(q, (-31, -31), (0, 1))); z = ft(f*w[c])
        if dx is not None: z = z-2j*np.pi*(v*ft(f*w[c]*dx)+u*ft(f*w[c]*dy))
        tot = tot+z*K
    if b: tot = tot*(np.hypot(u, v) < .26)
    return np.fft.irfft2(tot, s=(m, m))[PAD:-PAD, PAD:-PAD]
for seed in map(int, sys.argv[1:]):
    o, x, y, v, b, fb, fv = field(seed); sn = fv/881; t = np.interp(np.log2(np.maximum(sn, 1e-6)), np.log2(MID), np.arange(10)); k = np.minimum(t.astype(int), 8); a = t-k; w = np.zeros((10, len(x))); w[k, np.arange(len(x))] = 1-a; w[k+1, np.arange(len(x))] += a; out = {}
    ox, oy = REG[:, (np.rint(y).astype(int)//16).clip(0, 63), (np.rint(x).astype(int)//16).clip(0, 63)]; one = np.ones((1, len(x)))
    for nm, T in (("exact", EX), ("half", EX+HALF)):
        z = o.copy()
        for q, f in ((0, fb), (1, fv)): z[q] += render(q, x, y, f, T[:, q], w, *((ox, oy) if q == 0 else ()))-render(q, x, y, f, BASE[q][None], one)
        out["obs_"+nm] = z.astype(np.float32)
    c = render(1, x, y, fv, BASE[1][None], one); print(seed, "check: simulated frame minus my rendering of it, rms F555W", (o[1]-c).std().round(1), "(noise and faint light; frame rms", o[1].std().round(1), "); change by the PSF errors rms", [(out["obs_exact"][q]-o[q]).std().round(1) for q in (0, 1)], flush=True)
    i = (x > -.5) & (x < P-.5) & (y > -.5) & (y < P-.5); np.savez(HERE/f"sim/f{seed}.npz", x=x[i], y=y[i], v=v[i], b=b[i], fv=fv[i], fb=fb[i], obs_none=o.astype(np.float32), **out)
