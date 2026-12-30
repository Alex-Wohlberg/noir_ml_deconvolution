import sys, subprocess, os; sys.path.insert(0, '/home/alex/noir_ml/mycode/overnight/solver'); import numpy as np
SMALL = '/home/alex/noir_ml/global/ml-decon/m32sim_arms/ckpt_m32sim_f555w_small/best.pt'; H='/home/alex/noir_ml/mycode/overnight/solver/cache/chk2'
for n in (1, 2):
    subprocess.run([sys.executable, 'admm_diffusion_deconvolve.py', '--split-norms', '--renoise', '--no-fits', '--indices', '70:71', '--gain', '1.0', '--rho', '0.1', '--rho-scale', '1.05', '--eta', '0.0', '--seed', '3', '--denoise-steps', '4', '--t-max', '188', '--t-min', '1', '--lam', '0.01', '--sparse-tau', '0', '--iters', str(n), '--ckpt', SMALL, '--data-dir', '/home/alex/noir_ml/global/ml-decon/data/m32_fullj_sc_ast1_f555w', '--psf-file', 'psf_m32v_v2_centred.fits', '--sky', '226.292', '--out-dir', f'{H}_{n}'], cwd='/home/alex/noir_ml/mycode', stdout=subprocess.DEVNULL, check=True)
from solve_lib import *
torch.set_num_threads(1); net, _, ck = load_checkpoint(SMALL, 'cpu'); dat = data(ck, '_ast1', 'f555w', [70])
for n in (1, 2):
    o = np.load(f'{H}_{n}/val_recon.npy')[0, 0]; r = solve(net, dat, 'f555w', schedule(n), [3])[0][0]; d = abs(r-o); print(n, np.sqrt((d**2).mean()/(o**2).mean()), d.max(), np.unravel_index(d.argmax(), d.shape), o.max(), r.max())
print(ck['dataset_norm'])
