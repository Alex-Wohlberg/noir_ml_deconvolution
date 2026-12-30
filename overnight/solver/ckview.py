"""turn a paused run's checkpoint into a result file the analysis scripts can read: ckview.py NAME FRAME nseed"""
from solve_lib import *
n, f, ns = sys.argv[1], sys.argv[2], int(sys.argv[3]); q = torch.load(HERE/f'cache/ck_{n}{f}.pt', weights_only=False); k, z, u, acc, na, S, calls, fix = q['s']
sh = lambda a: a.reshape(ns, -1, 128, 128); sc = schedule(450); np.savez(HERE/f'cache/res/{n}_part.npz', calls=calls, sched=np.array([(a, b, len(g)) for a, b, g in sc]), **{f: sh(z[:, 0].numpy().astype(np.float32))}, **{f'{f}@{j}': sh(v) for j, v in S.items()}); print('iteration', k, sorted(S))
