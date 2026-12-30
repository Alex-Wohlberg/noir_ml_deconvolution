"""Seed scatter of a trial over that of the full solve, and flux bias, with errors from resampling whole tiles (1000x).
python ratio.py BAND GROUPS names"""
from score_lib import *; from report import load
band, gs, names = sys.argv[1], sys.argv[2], sys.argv[3:]; g = [(a.split(':')[0], [int(t) for t in a.split(':')[1].split(',')]) for a in gs.split(';')]; s = Scorer(g, band)
tid = np.concatenate([l['k']+1000*i for i, l in enumerate(s.L)]); T = np.unique(tid); W = [np.flatnonzero(tid == t) for t in T]; rng = np.random.default_rng(0)
B = [(16, 21), (21, 22), (22, 22.5), (22.5, 23), (23, 23.5), (21, 23), (16, 23.5)]; pre = {}
def prep(F):
    N = np.maximum(s.avg, 1e-9)
    for lo, hi in zip(EDG[:-1], EDG[1:]): q = (s.m >= lo) & (s.m < hi); N[q] = np.maximum(s.avg[q], np.median(s.avg[q])*.3)
    return F/N, (F.mean(0)-s.avg)/N
def sd(f, i): return np.sqrt(np.mean([mad(f[a][i]-f[b][i])**2/2 for a in range(len(f)) for b in range(a)]))*1.0857
f0, _ = prep(s.F); print(f'{band}: scatter ratio trial/full (error) | bias, mag, + fainter (error);  tiles {len(T)}'); print(' '*12, '  '.join(f'{a}-{b}'.center(26) for a, b in B))
draws = [np.concatenate([W[k] for k in rng.integers(len(T), size=len(T))]) for _ in range(1000)]
for n in names:
    f, d = prep(s.flux([load(n, x)[0] for x, _ in g])); o = []
    for lo, hi in B:
        k = (s.m >= lo) & (s.m < hi); st = lambda i: (sd(f, i)/sd(f0, i), -1.0857*np.median(d[i])); v = st(np.flatnonzero(k)); b = np.array([st(i[k[i]]) for i in draws]); e = 1.4826*np.median(np.abs(b-np.median(b, 0)), 0)
        o.append(f'{v[0]:.2f}({e[0]:.2f}) {v[1]:+.3f}({e[1]:.3f})'.center(26))
    print(f'{n:12s}', '  '.join(o))
