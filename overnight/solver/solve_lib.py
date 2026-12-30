"""Experimental re-implementation of the production ADMM loop (conditional prior,
--renoise, --split-norms, gain 1) with schedule and noise options, on the CPU.
test_same.py checks it against admm_diffusion_deconvolve.py itself."""
import json, re, sys, time; from pathlib import Path; sys.path.insert(0, '/home/alex/noir_ml/mycode')
import numpy as np, torch
from model_denoise import load_checkpoint, model_eps
from red_pnp_deconvolve import TorchNorm, load_kernel, make_otf
from train_conditional_diffusion import cosine_alpha_bar
from fastnet import FastNet
MY = Path('/home/alex/noir_ml/mycode'); D = Path('/home/alex/noir_ml/global/ml-decon/data'); R = Path('/home/alex/noir_ml/results/cmd_fullframe'); HERE = MY/'overnight/solver'
PSF = {'f435w': 'psf_m32_v2_centred.fits', 'f555w': 'psf_m32v_v2_centred.fits'}
torch.set_num_threads(3)
AB = cosine_alpha_bar(1000, dtype=torch.float64); SIG = ((1-AB)/AB).sqrt()

def network(path='/home/alex/noir_ml/results/twoband/best.pt'):
    m, T, ck = load_checkpoint(path, 'cpu'); return FastNet(m), ck

def data(ck, frame, band, tiles):
    """observed flux, conditioning, sky (from the production log of that strip), ideal norm"""
    d = D/f'm32_fullj_sc{frame}_{band}'; dn = json.loads((d/'norm.json').read_text())
    n = next(n for n in ck.get('dataset_norms') or [ck['dataset_norm']] if np.isclose(n['observed']['median'], dn['observed']['median'], rtol=1e-4))
    z = torch.from_numpy(np.load(d/'val_observed.npy', mmap_mode='r')[tiles]).double(); b = TorchNorm(dn['observed']).inverse(z)
    sky = []
    for t in tiles:
        L = (R/f'cmd_bands_full_joint_sc{frame}_s10'/band/f'chunk_{t//32*32:04d}.log').read_text(); sky.append(float(re.search(r'sky mean ([\d.]+)', L)[1]))
    return b, TorchNorm(n['observed']).forward(b), torch.tensor(sky, dtype=torch.float64)[:, None, None, None], TorchNorm(n['ideal'])

def schedule(iters=450, rho0=.1, scale=1.05, rho_end=None, cap=None, steps=4, lam=.01, t_max=188, t_min=1):
    """[(rho, t0, chain grid)] per iteration. steps: int, or function of t0."""
    if rho_end is not None: scale = (rho_end/rho0)**(1/(iters-1))
    out = []
    for k in range(iters):
        rho = rho0*scale**k; rho = min(rho, cap) if cap else rho
        t = max(t_min, min(int((SIG-(lam/rho)**.5).abs().argmin()), t_max)); n = steps(t) if callable(steps) else steps
        out.append((rho, t, [t] if n <= 1 else list(np.unique(np.linspace(0, t, n).astype(int))[::-1])))
    return out

def chain(net, z, y, grid, noise):
    """tweedie_chain(eta=0, clamp 0..1, renoise) with the noise passed in"""
    t0 = grid[0]; x = AB[t0].sqrt()*z
    if noise is not None: x = x+(1-AB[t0]).sqrt()*noise
    for i, t in enumerate(grid):
        eps = model_eps(net, x, y, torch.full((len(z),), int(t))); z0 = ((x-(1-AB[t]).sqrt()*eps)/AB[t].sqrt()).clamp(0, 1)
        if i+1 < len(grid): n = grid[i+1]; x = AB[n].sqrt()*z0+(1-AB[n]).sqrt()*eps
    return z0

@torch.no_grad()
def solve(net, dat, band, sched, seeds, noise='fresh', draws=None, avg=None, snaps=(), z0=None, u0=None, verbose=0, gens=None, state=False, batch=8, ckpt=None, every=20, pause=None):
    """dat = data(...) with one entry per run; seeds = one per run.
    noise(k) or str: 'fresh', 'fixed', 'pair' (+n,-n on successive iterations), 'none', 'early:K' (fresh before K, none after)
    draws(t0) -> M, number of noise draws averaged (in flux) in that denoising step (antithetic pairs if M is even)
    avg = first iteration of the averaging window (output only). Returns recon, {k: snapshot}, calls per tile"""
    b, y, sky, idn = dat; B, _, H, W = b.shape; K = make_otf(load_kernel(str(MY/PSF[band])), (H, W), 'cpu')
    K2 = (K.conj()*K).real; Kb = K.conj()*torch.fft.rfft2(b-sky); z = b.clone() if z0 is None else z0.clone(); u = torch.zeros_like(b) if u0 is None else u0.clone()
    gens = gens or [torch.Generator().manual_seed(int(s)) for s in seeds]; rnd = lambda: torch.stack([torch.randn((1, H, W), generator=g, dtype=torch.float64) for g in gens])
    fix = None; calls = 0; acc = None; na = 0; S = {}; s0 = time.time(); k0 = 0
    if ckpt and Path(ckpt).exists():      # resume a killed run exactly (generator states included)
        q = torch.load(ckpt, weights_only=False); k0, z, u, acc, na, S, calls, fix = q['s']; [g.set_state(a) for g, a in zip(gens, q['g'])]; print('  resumed at', k0, flush=True)
    for k, (rho, t0, grid) in enumerate(sched):
        if k < k0: continue
        if ckpt and k > k0 and k % every == 0:
            torch.save({'s': (k, z, u, acc, na, S, calls, fix), 'g': [g.get_state() for g in gens]}, str(ckpt)+'.tmp'); Path(str(ckpt)+'.tmp').replace(ckpt); print(f'  it {k} t {t0} calls {calls} {time.time()-s0:.0f}s', flush=True)
        if pause and k >= pause: raise RuntimeError(f'paused at {k}, checkpoint kept')
        x = torch.fft.irfft2((Kb+rho*torch.fft.rfft2(z-u))/(K2+rho), s=(H, W)); v = idn.forward(x+u); M = draws(t0) if draws else 1; zs = 0
        for j in range(M):
            if noise == 'none' or (noise.startswith('early') and k >= int(noise.split(':')[1])): n = None
            elif noise == 'fixed': fix = rnd() if fix is None else fix; n = fix
            elif noise == 'pair': fix = rnd() if k % 2 == 0 else -fix; n = fix
            elif M % 2 == 0: fix = rnd() if j % 2 == 0 else -fix; n = fix
            else: n = rnd()
            q = torch.cat([chain(net, v[i:i+batch], y[i:i+batch], grid, None if n is None else n[i:i+batch]) for i in range(0, B, batch)])
            zs = zs+idn.inverse(q); calls += len(grid)
        z = zs/M; u = u+x-z
        if avg is not None and k >= avg: acc = z.clone() if acc is None else acc+z; na += 1
        if k+1 in snaps: S[k+1] = (z.clone(), u.clone(), calls) if state else z[:, 0].float().numpy().copy()
        if verbose and k % verbose == 0: print(f'  it {k} rho {rho:.3g} t {t0} calls {calls} {time.time()-s0:.0f}s', flush=True)
    return (acc/na if na else z)[:, 0].numpy(), S, calls

def knots(spec, steps=4, lam=.01, t_max=188, t_min=1):
    """schedule from 'k:rho,k:rho,...', geometric in between; same meaning as admm_quiet.py --rho-knots"""
    kr = [(int(a.split(':')[0]), float(a.split(':')[1])) for a in spec.split(',')]; k = np.arange(kr[-1][0]+1); out = []
    for r in np.exp(np.interp(k, [a for a, _ in kr], [np.log(b) for _, b in kr])): out += schedule(1, rho0=float(r), steps=steps, lam=lam, t_max=t_max, t_min=t_min)
    return out
