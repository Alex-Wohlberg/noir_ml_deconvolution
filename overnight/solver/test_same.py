"""Does solve_lib reproduce admm_diffusion_deconvolve.py? Same seed, one tile, 6 iterations."""
import subprocess, os
from solve_lib import *
T = 70; out = HERE/'cache/test_same'; net, ck = network(); d = D/'m32_fullj_sc_ast1_f555w'; dat = data(ck, '_ast1', 'f555w', [T])
subprocess.run([sys.executable, '-u', 'admm_diffusion_deconvolve.py', '--prior', 'cond', '--split', 'val', '--indices', f'{T}:{T+1}', '--split-norms', '--gain', '1.0', '--sparse-tau', '0', '--rho', '0.1', '--rho-scale', '1.05', '--eta', '0.0', '--avg-last', '0', '--seed', '3', '--denoise-steps', '4', '--t-max', '188', '--t-min', '1', '--lam', '0.01', '--renoise', '--iters', '6', '--n-show', '0', '--no-fits', '--ckpt', '/home/alex/noir_ml/results/twoband/best.pt', '--data-dir', str(d), '--psf-file', PSF['f555w'], '--sky', str(float(dat[2])), '--out-dir', str(out)], cwd=MY, check=True, stdout=open(HERE/'cache/test_same.log', 'w'), stderr=subprocess.STDOUT)
a = np.load(out/'val_recon.npy')[0, 0]; s = time.time(); r, _, c = solve(net, dat, 'f555w', schedule(6), [3]); r = r[0]
print('calls', c, 'time/call', (time.time()-s)/c, ' max |diff| / max', abs(a-r).max()/a.max(), ' rms diff / rms', ((a-r)**2).mean()**.5/(a**2).mean()**.5)
