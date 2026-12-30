"""python report.py BAND FRAME:tiles[;FRAME:tiles] name[@snap] ...   -> table against the cached full runs"""
from score_lib import *
def load(name, frame):
    """name, name@k (stopped at iteration k), name~N (average of the first N seeds, calls counted N times)"""
    name, _, m = name.partition('~'); n, _, k = name.partition('@'); z = np.load(HERE/f'cache/res/{n}.npz'); c = int(z['calls']) if not k else int(np.cumsum(z['sched'][:, 2])[int(k)-1])
    a = z[f'{frame}@{k}' if k else frame].astype(float); return (a, c) if not m else (a[:int(m)].mean(0)[None], c*int(m))
if __name__ == '__main__':
    band, gs, names = sys.argv[1], sys.argv[2], [a for a in sys.argv[3:] if a[0] != '-']; g = [(a.split(':')[0], [int(t) for t in a.split(':')[1].split(',')]) for a in gs.split(';')]
    s = Scorer(g, band); print('stars per bin', np.histogram(s.m, EDG)[0]); full_ = s.row('FULL: 4 single runs', s.ref, 1172); half = sigma1(full_['dist'], True)/2; full_['est'] = sigma1(full_['dist'], True)
    rows = [full_, s.row('FULL: average of 3 (4 ways)', [np.stack([np.delete(q, i, 0).mean(0) for i in range(4)]) for q in s.ref], 3516), s.row('FULL: average of 4', [q.mean(0)[None] for q in s.ref], 4688)]; rows[1]['est'] = rows[2]['est'] = [0]*len(rows[0]['est'])
    for n in names:
        L = [load(n, f) for f, _ in g]; r = s.row(n, [a for a, _ in L], L[0][1]); r['est'] = np.sqrt(np.maximum(np.array(r['dist'])**2-half**2, 0)); rows.append(r)
    table(rows); print('single-run scatter inferred from distance to the 4-run average (own noise of the average removed: /sqrt(1.25), or /sqrt(.75) for its members):')
    for r in rows: print(f"{r['name'][:34]:34s}", ' '.join(f'{x:6.3f}' for x in r['est']))
    # planted stars: 5x5 light at the true place against the truth
    if '--planted' not in sys.argv: sys.exit()
    P = [p for p in s.pl]; mg = np.concatenate([p[:, 3] for p in P]); a = META[band]['normalization']['scale_a']
    def pf(ims): return np.array([np.concatenate([box(im[j], 5)[p[:, 0].astype(int), np.rint(p[:, 1]).astype(int), np.rint(p[:, 2]).astype(int)]/a/p[:, 4] for im, p in zip(ims, P)]) for j in range(len(ims[0]))])
    print('planted stars, 5x5 light / truth: median, robust scatter   ' + '   '.join(f'{lo}-{hi} n={((mg>=lo)&(mg<hi)).sum()}' for lo, hi in ((21, 22.5), (22.5, 23.5), (23.5, 25))))
    for n, ims in [('FULL single', s.ref), ('FULL avg of 4', [r.mean(0)[None] for r in s.ref])]+[(n, [load(n, f)[0] for f, _ in g]) for n in names]:
        q = pf(ims); print(f'{n[:34]:34s}', '   '.join(f'{np.median(q[:, k]):.3f} {np.mean([mad(v) for v in q[:, k]]):.3f}' for k in ((mg >= lo) & (mg < hi) for lo, hi in ((21, 22.5), (22.5, 23.5), (23.5, 25)))))
