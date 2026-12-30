# A: the last ~300 iterations alone. Start from finished GPU images and keep iterating at t=1 with the data term gone.
from score_lib import full
g = [('_ast1', [119, 131, 168, 202])]
sc = [(1e6, 1, [1, 0])]*60
job('walk60', g, 'f555w', sc, [1, 2], snaps=(1, 2, 5, 10, 20, 40, 60), init={'_ast1': torch.from_numpy(np.concatenate([full('cmd_bands_full_joint_sc', '_ast1', 'f555w', g[0][1], '')]*2)[:, None])})
