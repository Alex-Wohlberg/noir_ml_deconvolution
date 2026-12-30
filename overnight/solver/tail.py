"""What the late iterations do, from one run with snapshots: python tail.py NAME BAND k0"""
from score_lib import *
name, band, k0 = sys.argv[1], sys.argv[2], int(sys.argv[3]); z = np.load(HERE/f'cache/res/{name}.npz'); fr = [f for f in z.files if f.startswith('_ast') and '@' not in f][0]
tiles = [int(t) for t in sys.argv[4].split(',')]; s = Scorer([(fr, tiles)], band); L = s.L[0]; ks = sorted(int(f.split('@')[1]) for f in z.files if '@' in f); E = [16, 19.5, 21, 22, 22.5, 23, 23.5]
def pos(im):   # light-weighted centroid in 5x5 around the list position, clipped at 0
    im = np.maximum(im-np.array([sky_stats(t)[0] for t in im])[:, None, None], 0); yy, xx = np.mgrid[-2:3, -2:3]
    p = np.stack([im[L['k'], L['y']+a, L['x']+b] for a, b in zip(yy.ravel(), xx.ravel())], 1); w = p.sum(1)+1e-9; return np.stack([p@yy.ravel()/w, p@xx.ravel()/w])
im = {k: z[f'{fr}@{k}'].astype(float) for k in ks}; ns = len(im[ks[0]]); im[ks[-1]+0] = im[ks[-1]]
F = {k: s.flux([im[k]]) for k in ks}; Fg = s.F; A = s.avg; Pg = np.array([pos(r) for r in s.ref[0]]); Pa = pos(s.ref[0].mean(0)); PP = {k: np.array([pos(im[k][j]) for j in range(ns)]) for k in ks}
bins = [(a, b, (s.m >= a) & (s.m < b)) for a, b in zip(E[:-1], E[1:])]; mg = lambda f, q: -1.0857*(f[..., q]-A[q])/np.maximum(A[q], np.median(A[q])*.3)
show = [k for k in ks if k in (20, 40, 60, 80, 100, 110, 120, 130, 140, 145, 150, 160, 180, 200, 250, 300, 350, 400) or k == ks[-1]]
print('bins', [f'{a}-{b} n={q.sum()}' for a, b, q in bins])
print('\nQ1  stop at k: median offset from the 4-run average (mag, + fainter) | scatter about it (one run) | position scatter about it (px, per axis)')
def line(lab, f, p): print(f'{lab:>14s} ', ' '.join(f'{np.median(mg(f, q)):+.3f}' for *_, q in bins), ' | ', ' '.join(f'{np.mean([mad(x) for x in mg(f, q)]):.3f}' for *_, q in bins), ' | ', ' '.join(f'{np.mean([mad(p[j][c][q]-Pa[c][q]) for j in range(len(p)) for c in (0, 1)]):.3f}' for *_, q in bins))
line('GPU singles', Fg, Pg)
g3 = np.array([Fg[i]-0 for i in range(4)])
for k in show: line(f'stop {k}', F[k], PP[k])
print('\nQ1  change k0 -> k within the SAME run: median (mag), scatter/1, position scatter')
for k in [k for k in show if k > k0]: print(f'{k0}->{k:4d} ', ' '.join(f'{np.median(-1.0857*(F[k][:, q]-F[k0][:, q])/A[q]):+.3f}({mad(-1.0857*(F[k][:, q]-F[k0][:, q])/A[q]):.3f})' for *_, q in bins), ' | ', ' '.join(f'{mad((PP[k]-PP[k0])[:, :, q]):.3f}' for *_, q in bins))
print('\nQ2  average of snapshots k0..k of ONE run, against the 4-run average (same columns as Q1)')
for k in [k for k in show if k > k0]:
    w = [j for j in ks if k0 <= j <= k]; m = np.mean([im[j] for j in w], 0); line(f'mean {k0}-{k}', s.flux([m]), np.array([pos(m[j]) for j in range(ns)]))
print('\nQ2  memory: rank correlation of a star\'s offset at k0 with its offset at k: brightness | position (offsets from the 4-run average)')
from scipy.stats import spearmanr
for k in [k for k in show if k > k0]: print(f'{k0}->{k:4d} ', ' '.join(f'{spearmanr(mg(F[k0], q).ravel(), mg(F[k], q).ravel())[0]:+.2f}' for *_, q in bins), ' | ', ' '.join(f'{spearmanr((PP[k0]-Pa)[:, :, q].ravel(), (PP[k]-Pa)[:, :, q].ravel())[0]:+.2f}' for *_, q in bins))
print('\nQ3  brightest stars one by one: F555W, light relative to the 4-run average at k = ', [k for k in show if k >= 100])
for i in np.argsort(s.m)[:12]: print(f'{s.m[i]:.2f}', ' '.join(f'{np.mean(F[k][:, i])/A[i]:.3f}' for k in show if k >= 100), '| GPU singles', ' '.join(f'{f[i]/A[i]:.3f}' for f in Fg))
print('\nQ3  drift: mean light of each star over an early and a late window of the same run, late minus early (mag, + = loses light); error = robust scatter/sqrt(n)*1.25')
K = [k for k in ks if k >= 130]; W = [(130, 170), (170, 230), (230, 290), (290, 350), (350, 400), (400, 450)]; avgw = lambda a, b: np.mean([F[k] for k in ks if a <= k <= b], 0)
base = avgw(130, 170)
for a, b in W[1:]:
    if ks[-1] < b-6: continue
    d = -2.5*np.log10(np.maximum(avgw(a, b), 1)/np.maximum(base, 1)).mean(0); print(f'{a}-{b} vs 130-170 ', ' '.join(f'{np.median(d[q]):+.3f}({1.25*mad(d[q])/q.sum()**.5:.3f})' for *_, q in bins), '| worst bright star', f'{d[s.m < 21].max():+.2f}', '| scatter of d', ' '.join(f'{mad(d[q]):.3f}' for *_, q in bins))
print('\nQ2  memory between brightness (3x3 light) at lag n iterations, tail only (k >= 145): correlation of a star\'s offset from ITS OWN run mean / from the 4-run average corrected for the shared noise of that average')
T_ = [k for k in ks if k >= 145]
if len(T_) > 10:
    X = np.array([mg(F[k], slice(None))[0] for k in T_]); 
    for lag in (1, 2, 4, 8, 16, 32, 48):
        if lag >= len(T_): break
        o = []
        for *_, q in bins:
            Y = X[:, q]; Y = np.clip(Y, -1.5, 1.5); c = np.mean([np.mean(Y[i]*Y[i+lag]) for i in range(len(Y)-lag)])-np.mean(Y)**2; v = np.mean(Y**2)-np.mean(Y)**2
            Z = np.clip(mg(Fg, q), -1.5, 1.5); n4 = np.mean(Z**2)/3       # variance of the 4-run average = (variance of one run about it)/3
            o.append((c-n4)/(v-n4))
        print(f'lag {5*lag:3d} it ', ' '.join(f'{a:+.2f}' for a in o))
    print('rms offsets (mag, clipped at 1.5): one run', ' '.join(f'{np.sqrt(np.mean(np.clip(X[:, q], -1.5, 1.5)**2)):.3f}' for *_, q in bins), '| tail mean of that run', ' '.join(f'{np.sqrt(np.mean(np.clip(X[:, q].mean(0), -1.5, 1.5)**2)):.3f}' for *_, q in bins), '| GPU single', ' '.join(f'{np.sqrt(np.mean(np.clip(mg(Fg, q), -1.5, 1.5)**2)*4/3*1.25):.3f}' for *_, q in bins))
print('\ncatalogue test: share of the rival / cross lists found (to 23.5), stop at k and tail means');
for lab, a in [(f'stop {k}', im[k]) for k in show if k >= 60]+[(f'mean 145-{k}', np.mean([im[j] for j in ks if 145 <= j <= k], 0)) for k in show if k > 160]:
    p, r = s.agree([a]), s.agree([a], lists=s.LC); print(f'{lab:>14s} {p[1][0]:.3f} {r[1][0]:.3f} sharpness {s.conc([a]):.3f}')
