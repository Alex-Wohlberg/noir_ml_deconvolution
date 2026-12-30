"""inferred single-run scatter (distance from the average of the OTHER three full runs, /sqrt(4/3)) for each full run, and the trials' runs against the same four triples"""
from score_lib import *; from report import load
g = [('_ast2', [0, 11, 33, 96, 103, 143, 170, 221])]; s = Scorer(g, 'f435w'); tr = [np.delete(s.F, i, 0).mean(0) for i in range(4)]
def d(f, a): return [1.0857*mad((f[q]-a[q])/np.maximum(s.avg[q], np.median(s.avg[q])*.3))/(4/3)**.5 for lo, hi in ((21, 22), (22, 22.5), (22.5, 23), (23, 23.5)) for q in [(s.m >= lo) & (s.m < hi)]]
for i in range(4): print('full run', i, np.round(d(s.F[i], tr[i]), 3))
for n in ('cB_s80', 'cB_s25_4', 'cB_pair'):
    for f in s.flux([load(n, g[0][0])[0]]): print(n, np.round(np.mean([d(f, a) for a in tr], 0), 3))
