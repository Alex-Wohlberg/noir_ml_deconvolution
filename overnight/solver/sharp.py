"""How concentrated are star images: python sharp.py BAND GROUPS name~N ... ; light in the central pixel and in 3x3, over 5x5, stars to 22.5 / 23.5"""
from score_lib import *; from report import load
band, gs, names = sys.argv[1], sys.argv[2], sys.argv[3:]; g = [(a.split(':')[0], [int(t) for t in a.split(':')[1].split(',')]) for a in gs.split(';')]; s = Scorer(g, band)
def q(ims):
    """at each image's OWN brightest pixel within 1 px of the listed place"""
    o = []; R_ = []
    for j in range(len(ims[0])):
        v = []
        for im, l in zip(ims, s.L):
            z = im[j]-np.array([sky_stats(t)[0] for t in im[j]])[:, None, None]; c = np.stack([z[l['k'], l['y']+dy, l['x']+dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)]); w = c.argmax(0); y, x = l['y']+w//3-1, l['x']+w % 3-1
            b5 = np.maximum(box(im[j], 5)[l['k'], y, x], 1); v.append(np.stack([np.clip(box(im[j], n)[l['k'], y, x], 0, None)/b5 for n in (1, 3)]))
        R_.append(np.clip(np.concatenate(v, 1), 0, 1))
    return [np.mean(R_, 0)[:, (s.m >= lo) & (s.m < hi)] for lo, hi in ((16, 21), (21, 22), (22, 22.5), (22.5, 23.5))]
ref = {'FULL single': q(s.ref), 'FULL avg of 4': q([r.mean(0)[None] for r in s.ref])}; 
for i in range(4): ref[f'FULL avg without run {i}'] = q([np.delete(r, i, 0).mean(0)[None] for r in s.ref])
print('mean of centre/5x5 and 3x3/5x5 in 16-21, 21-22, 22-22.5, 22.5-23.5   (difference from FULL avg of 4, paired error)')
for n, v in {**ref, **{n: q([load(n, f)[0] for f, _ in g]) for n in names}}.items():
    b = ref['FULL avg of 4']; print(f'{n:24s}', '  '.join(f'{a[0].mean():.3f} {a[1].mean():.3f} ({(a[0]-c[0]).mean():+.3f}+-{(a[0]-c[0]).std()/len(a[0])**.5:.3f}, {(a[1]-c[1]).mean():+.3f}+-{(a[1]-c[1]).std()/len(a[1])**.5:.3f})' for a, c in zip(v, b)))
