import sys; sys.path.insert(0, '/home/alex/noir_ml/mycode/overnight/solver')
from solve_lib import *
torch.set_num_threads(1); SMALL = '/home/alex/noir_ml/global/ml-decon/m32sim_arms/ckpt_m32sim_f555w_small/best.pt'
net, _, ck = load_checkpoint(SMALL, 'cpu'); dat = data(ck, '_ast1', 'f555w', [70]); o = np.load(HERE/'cache/test_patch/orig/val_recon.npy')[0, 0]; rel = lambda a, b: np.sqrt(((a-b)**2).mean()/(b**2).mean())
r = solve(net, dat, 'f555w', schedule(8), [3])[0][0]; print('fresh, plain net', rel(r, o))
b2 = (dat[0]*(1+1e-7),)+dat[1:]; print('input changed by 1e-7', rel(solve(net, b2, 'f555w', schedule(8), [3])[0][0], r))
