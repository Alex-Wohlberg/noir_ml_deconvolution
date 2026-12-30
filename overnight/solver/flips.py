"""How often does the brightest pixel of a star sit elsewhere in another run of the same setting? python flips.py BAND GROUPS names"""
from score_lib import *; from report import load
band, gs, names = sys.argv[1], sys.argv[2], sys.argv[3:]; g = [(a.split(':')[0], [int(t) for t in a.split(':')[1].split(',')]) for a in gs.split(';')]; s = Scorer(g, band)
def pk(ims):
    o = []
    for j in range(len(ims[0])): o.append(np.concatenate([np.stack([im[j][l['k'], l['y']+dy, l['x']+dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)]).argmax(0) for im, l in zip(ims, s.L)]))
    return np.array(o)
def rate(p, r=None): return np.mean([p[i] != p[j] for i in range(len(p)) for j in range(i)], 0) if r is None else np.mean([a != b for a in p for b in r], 0)
G = pk(s.ref); base = rate(G); B = ((16, 21), (21, 22), (22, 22.5), (22.5, 23), (23, 23.5))
print('share of stars whose brightest pixel differs between two runs, 16-21, 21-22, 22-22.5, 22.5-23, 23-23.5'); Q = [(s.m >= a) & (s.m < b) for a, b in B]
print(f"{'FULL v FULL':26s}", '  '.join(f'{base[q].mean():.3f}' for q in Q))
for n in names:
    p = pk([load(n, f)[0] for f, _ in g])
    for lab, r in (('v itself', rate(p) if len(p) > 1 else None), ('v FULL', rate(p, G))):
        if r is not None: print(f'{n+" "+lab:26s}', '  '.join(f'{r[q].mean():.3f} ({(r-base)[q].mean():+.3f}+-{(r-base)[q].std()/q.sum()**.5:.3f})' for q in Q))
