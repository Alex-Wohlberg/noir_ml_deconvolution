"""admm_quiet.py: (1) options off = byte-identical to admm_diffusion_deconvolve.py; (2) options on = what was tested in solve_lib."""
import subprocess, os, sys; from pathlib import Path; import numpy as np      # torch is loaded only after the script runs (memory)
MY = Path('/home/alex/noir_ml/mycode'); D = Path('/home/alex/noir_ml/global/ml-decon/data'); HERE = MY/'overnight/solver'; PSF = {'f555w': 'psf_m32v_v2_centred.fits'}
SMALL = '/home/alex/noir_ml/global/ml-decon/m32sim_arms/ckpt_m32sim_f555w_small/best.pt'; T = 70; d = D/'m32_fullj_sc_ast1_f555w'; SKY = '226.292'; env = dict(os.environ, PYTHONPATH=str(MY))
def run(script, name, *extra, n=8):
    out = HERE/f'cache/test_patch/{name}'; out.mkdir(parents=True, exist_ok=True); a = dict(prior='cond', split='val', indices=f'{T}:{T+1}', gain='1.0', rho='0.1', rho_scale='1.05', eta='0.0', seed='3', denoise_steps='4', t_max='188', t_min='1', lam='0.01', iters=str(n), n_show='0', ckpt=SMALL, data_dir=str(d), psf_file=PSF['f555w'], sky=SKY, out_dir=str(out))
    c = [sys.executable, str(script), '--split-norms', '--renoise', '--no-fits', '--no-plot-linear', '--sparse-tau', '0']+[q for k, v in a.items() for q in ('--'+k.replace('_', '-'), v)]+list(extra); c.remove('--no-plot-linear')
    subprocess.run(c, cwd=MY, env=env, check=True, stdout=open(out/'log', 'w'), stderr=subprocess.STDOUT); return np.load(out/'val_recon.npy')
Q = HERE/'admm_quiet.py'; L = lambda n: (HERE/f'cache/test_patch/{n}/log').read_text().replace('/'+n, '')
R_ = {n: run(MY/'admm_diffusion_deconvolve.py' if n == 'orig' else Q, n, *x) for n, x in dict(orig=[], default=[], path=['--steps-by-t', '1:4'],
      draws=['--rho-end', '100', '--steps-by-t', '60:2', '--draws', '2'], pair=['--noise-mode', 'pair', '--rho-cap', '0.12'],
      fixed=['--noise-mode', 'fixed', '--renoise-until', '5'], d4=['--draws', '4', '--draws-t', '0', '170'], rep=['--repeats', '2'], knots=['--rho-knots', '0:0.1,3:0.277,7:0.5']).items()}
o = R_['orig']; print('1. defaults identical, bit for bit:', np.array_equal(o, R_['default']), '| same log:', L('orig') == L('default'), flush=True)
from solve_lib import *
from model_denoise import load_checkpoint
net, T_, ck = load_checkpoint(SMALL, 'cpu'); dat = data(ck, '_ast1', 'f555w', [T]); assert abs(float(dat[2])-float(SKY)) < 1e-9     # the plain network, as in the script
rel = lambda a, b: float(np.sqrt(((a-b)**2).mean()/(b**2).mean())); S = lambda sc, **k: solve(net, dat, 'f555w', sc, [3], **k)[0]
print('relative rms difference from the code the experiments used:')
print('2. new path, 4 steps everywhere, vs original:', rel(R_['path'], o))
print('3. --rho-end 100 --steps-by-t 60:2 --draws 2:', rel(R_['draws'][0], S(schedule(8, rho_end=100, steps=lambda t: 2 if t <= 60 else 4), draws=lambda t: 2)))
print('4. --noise-mode pair --rho-cap 0.12:', rel(R_['pair'][0], S(schedule(8, cap=.12), noise='pair')))
print('5. --draws 4 --draws-t 0 170:', rel(R_['d4'][0], S(schedule(8), draws=lambda t: 4 if t <= 170 else 1)), [l for l in L('d4').splitlines() if '[quiet]' in l])
q = [np.load(HERE/f'cache/test_patch/rep/val_recon_rep{i}.npy').astype(float) for i in (0, 1)]
print('5b. --rho-knots:', rel(R_['knots'][0], S(knots('0:0.1,3:0.277,7:0.5'))))
print('6. --repeats 2: first solve = the original run:', np.array_equal(q[0].astype(np.float32), o.astype(np.float32)), '| output = mean of the two, rel. diff', rel(R_['rep'], np.mean(q, 0)), '| second solve differs from the first by', rel(q[1], q[0]))
