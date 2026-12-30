"""Is a trial pulled toward the rival's image? slope of (trial - full average) on (rival - full average), per star, 3x3 light, own scale removed per magnitude bin"""
from score_lib import *; from report import load
band, gs, names = sys.argv[1], sys.argv[2], sys.argv[3:]; g = [(a.split(':')[0], [int(t) for t in a.split(':')[1].split(',')]) for a in gs.split(';')]; s = Scorer(g, band); a = META[band]['normalization']['scale_a']
R0 = []
for f, t in g: q = np.load(MY/f'rl_out/{f[1:]}_{band}.npy').astype(float)*a; R0.append(np.stack([q[i:i+128, j:j+128] for i, j in np.array(META[band]['corners'])[t]])[None])
r = s.flux(R0)[0]; o1, o2 = s.F[:2].mean(0), s.F[2:].mean(0)
print('slope toward the rival, in 21-22, 22-22.5, 22.5-23, 23-23.5 (0 = none; averaged over the two halves of the reference so its own noise does not enter)')
for n in ['FULL']+names:
    F = None if n == 'FULL' else s.flux([load(n, f)[0] for f, _ in g]).mean(0); v = []
    for lo, hi in ((21, 22), (22, 22.5), (22.5, 23), (23, 23.5)):
        k = (s.m >= lo) & (s.m < hi); w = []
        for A, B in ((o1, o2), (o2, o1)):      # x uses A as zero, y uses B
            N = np.maximum(s.avg[k], np.median(s.avg[k])*.3); x = np.clip((r-A)[k]/N, -1, 1); y = np.clip(((A if F is None else F)-B)[k]/N, -1, 1) if F is not None else np.clip((s.F[0 if A is o1 else 2]-B)[k]/N, -1, 1); x = x-np.median(x); y = y-np.median(y); w.append((x@y)/(x@x))
        v.append(np.mean(w))
    print(f'{n:14s}', ' '.join(f'{x:+.3f}' for x in v))
