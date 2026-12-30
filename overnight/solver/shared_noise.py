"""Do cross and the previous model share their random numbers (same seeds)? correlation of run-by-run offsets, same seed against different seed"""
from score_lib import *
g = [('_ast2', [0, 11, 33, 96, 103, 143, 170, 221])]; s = Scorer(g, 'f555w'); C = [refs(g[0][0], 'f555w', g[0][1], 'cmd_xb_cross')]
F, H = s.F, s.flux(C); q = (s.m > 21) & (s.m < 23.5); d = lambda F: np.clip((F-F.mean(0))/np.maximum(F.mean(0), 1), -1, 1)[:, q]; a, b = d(F), d(H)
print('rows: previous model run, columns: cross run (first, s10, s11, s12); brightness'); print(np.round([[np.corrcoef(x, y)[0, 1] for y in b] for x in a], 2))
P, Q = s.pos(s.ref), s.pos(C); a, b = [(np.clip(p-p.mean(0), -.5, .5))[:, :, q].reshape(4, -1) for p in (P, Q)]; print('position'); print(np.round([[np.corrcoef(x, y)[0, 1] for y in b] for x in a], 2))
