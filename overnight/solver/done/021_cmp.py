import resource
src = open(HERE/'test_patch.py').read(); body = src[src.index("print('relative rms"):]
SMALL_ = SMALL; T = 70; R_ = {n: np.load(HERE/f'cache/test_patch/{n}/val_recon.npy') for n in ('orig', 'default', 'path', 'draws', 'pair', 'fixed', 'd4', 'rep')}; o = R_['orig']; L = lambda n: (HERE/f'cache/test_patch/{n}/log').read_text().replace('/'+n, '')
net, _, ck = load_checkpoint(SMALL_, 'cpu'); dat = data(ck, '_ast1', 'f555w', [T])
globals().update(locals()); exec(body, globals()); print('peak MB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
