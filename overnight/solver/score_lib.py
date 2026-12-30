"""Per-star comparison of trial solves with the cached 4 full GPU runs of the same network.
Star list = peaks of the RIVAL's image of the same frame, so neither the reference nor the trial chose
its own stars. (First version used the 4-run average of cross. Wrong: cross and the previous model were run
with the same seeds, so they share noise maps, shared_noise.py, and that list favours the reference.) Fluxes: forced 3x3 box minus
own sky, at the list position. Magnitudes: ast_score's catalogue system."""
from solve_lib import *
from scipy.ndimage import maximum_filter, uniform_filter
from benchmark_eval import sky_stats
RUNS = ('', '_s10', '_s11', '_s12')
META = {b: json.loads((D/f'm32_fullj_sc_{b}/meta.json').read_text()) for b in PSF}
_mm = {}
def full(model, frame, band, tiles, run):
    p = R/f'{model}{frame}{run}'/band/'val_recon.npy'; return np.array(np.load(p, mmap_mode='r')[tiles][:, 0], np.float64)
def box(im, n=3): im = im-np.array([sky_stats(t)[0] for t in im])[:, None, None]; return uniform_filter(im, (0, n, n))*n*n
def refs(frame, band, tiles, model='cmd_bands_full_joint_sc'): return np.array([full(model, frame, band, tiles, r) for r in RUNS])
def starlist(frame, band, tiles, rival=False):
    a = META[band]['normalization']['scale_a']
    if rival: f = np.load(MY/f'rl_out/{frame[1:]}_{band}.npy').astype(float)*a; im = np.stack([f[i:i+128, j:j+128] for i, j in np.array(META[band]['corners'])[tiles]])
    else: im = refs(frame, band, tiles, 'cmd_xb_cross').mean(0)
    f = box(im); g = im-np.array([sky_stats(t)[0] for t in im])[:, None, None]
    e = np.zeros((128, 128), bool); e[5:-5, 5:-5] = True; k, y, x = np.nonzero((im >= maximum_filter(im, (0, 3, 3))) & (f > 0) & e)
    P, a = META[band]['photometry'], META[band]['normalization']['scale_a']
    m = -2.5*np.log10(f[k, y, x]/a/P['exptime'])+P['stmag_zp']; q = m < 24.5
    return dict(k=k[q], y=y[q], x=x[q], m=m[q])
def planted(frame, band, tiles):
    t = np.load(D/f'm32_ast/{frame[1:]}_stars.npz'); c = np.array(META[band]['corners'])[tiles]; o = []
    for i, (cy, cx) in enumerate(c):
        for j in np.flatnonzero((t['y'] >= cy) & (t['y'] < cy+128) & (t['x'] >= cx) & (t['x'] < cx+128)): o.append((i, t['y'][j]-cy, t['x'][j]-cx, t['v'][j] if band == 'f555w' else t['b'][j], t['fv'][j] if band == 'f555w' else t['fb'][j]))
    return np.array(o)
mad = lambda a: 1.4826*np.median(np.abs(a-np.median(a)))
EDG = [16, 19.5, 21, 22, 22.5, 23, 23.5, 24]
class Scorer:
    """groups = [(frame, tiles)], band; trial images as {(frame): array (nseed, ntile, 128,128)}"""
    def __init__(s, groups, band, edges=EDG):
        s.g, s.band, s.edges = groups, band, edges; s.LC = [starlist(f, band, t) for f, t in groups]; s.L = [starlist(f, band, t, True) for f, t in groups]; s.ref = [refs(f, band, t) for f, t in groups]
        s.m = np.concatenate([l['m'] for l in s.L]); s.F = s.flux(s.ref); s.avg = s.flux([r.mean(0)[None] for r in s.ref])[0]
        s.pl = [planted(f, band, t) for f, t in groups]
    def flux(s, ims): return np.array([np.concatenate([box(im[j])[l['k'], l['y'], l['x']] for im, l in zip(ims, s.L)]) for j in range(len(ims[0]))])
    def conc(s, ims):
        o = []
        for j in range(len(ims[0])):
            v = []
            for im, l in zip(ims, s.L):
                q = l['m'] < 22.5; i = l['k'][q], l['y'][q], l['x'][q]; f5 = box(im[j], 5)[i]; v += list(box(im[j], 1)[i]/f5)
            o.append(np.median(v))
        return np.mean(o)
    def agree(s, ims, lim=(22.5, 23.5), lists=None):
        """catalogue test: the N strongest peaks of one image against the N stars brighter than lim in the independent
        (cross, 4 runs) list; share of the list with a peak within 1 px. Same N for every method."""
        from scipy.spatial import cKDTree
        o = []
        for m in lim:
            v = []
            for j in range(len(ims[0])):
                h = n = 0
                for im, l in zip(ims, lists or s.L):
                    z = im[j]; f = box(z); e = np.zeros((128, 128), bool); e[5:-5, 5:-5] = True
                    k, y, x = np.nonzero((z >= maximum_filter(z, (0, 3, 3))) & (f > 0) & e); q = l['m'] < m; N = q.sum(); w = np.argsort(-f[k, y, x])[:N]
                    d, _ = cKDTree(np.c_[k[w]*1e3, y[w], x[w]]).query(np.c_[l['k']*1e3, l['y'], l['x']][q]); h += (d <= 1.01).sum(); n += N
                v.append(h/n)
            o.append((np.mean(v), np.std(v)))
        return o
    def pos(s, ims):
        yy, xx = np.mgrid[-2:3, -2:3]; o = []
        for j in range(len(ims[0])):
            v = []
            for im, l in zip(ims, s.L):
                g = np.maximum(im[j]-np.array([sky_stats(t)[0] for t in im[j]])[:, None, None], 0); p = np.stack([g[l['k'], l['y']+a, l['x']+b] for a, b in zip(yy.ravel(), xx.ravel())], 1); w = p.sum(1)+1e-9
                v.append(np.stack([p@yy.ravel()/w, p@xx.ravel()/w]))
            o.append(np.concatenate(v, 1))
        return np.array(o)
    def row(s, name, ims, calls, out=print):
        """ims: list per group of (nseed, ntile, H, W); returns dict of numbers per magnitude bin"""
        f = s.flux(ims); p = s.pos(ims); r = {'name': name, 'calls': calls, 'agree': s.agree(ims)+s.agree(ims, lists=s.LC), 'psd': [], 'conc': s.conc(ims), 'sd': [], 'bias': [], 'bias_err': [], 'dist': [], 'mean': [], 'n': []}
        for lo, hi in zip(s.edges[:-1], s.edges[1:]):
            q = (s.m >= lo) & (s.m < hi); A = s.avg[q]; N = np.maximum(A, np.median(A)*.3)
            r['n'].append(int(q.sum())); F = f[:, q]
            r['sd'].append(np.sqrt(np.mean([mad((F[i]-F[j])/N)**2/2 for i in range(len(F)) for j in range(i)]))*1.0857 if len(F) > 1 else np.nan)
            r['psd'].append(np.sqrt(np.mean([mad((p[i]-p[j])[:, q])**2/2 for i in range(len(F)) for j in range(i)])) if len(F) > 1 else np.nan)
            d = (F.mean(0)-A)/N; r['mean'].append(-1.0857*np.sum(F.mean(0)-A)/A.sum())               # mean light, mag, + = fainter than the average of 4
            one = [np.median((F[i]-A)/N) for i in range(len(F))]; r['bias'].append(-1.0857*np.median(d)); r['bias_err'].append(1.0857*1.25*mad(d)/len(d)**.5)
            r['dist'].append(1.0857*np.mean([mad((F[i]-A)/N) for i in range(len(F))]))
        return r
def sigma1(dist, member): return np.asarray(dist)/np.sqrt(.75 if member else 1.25)
def table(rows, edges=EDG, out=print):
    f = lambda v, p='5.3f': ' '.join(f'{x:{p}}' for x in v); b = '  '.join(f'{a:g}-{b:g}' for a, b in zip(edges[:-1], edges[1:])); out(f'magnitude bins: {b}')
    out('A. calls per tile | sharpness (peak/5x5) | share found, equal size, of the RIVAL list to 22.5, 23.5 and of the cross list (tilted to FULL) to 22.5, 23.5 | brightness scatter between seeds (mag)')
    for r in rows: out(f"{r['name'][:26]:26s} {r['calls']:5d} | {r['conc']:.3f} | "+' '.join(f'{a:.3f}({e:.3f})' for a, e in r['agree'])+f" | {f(r['sd'])}")
    out('B. median offset from the 4-run average (mag, + fainter; error) | position scatter between seeds (px per axis)')
    for r in rows: out(f"{r['name'][:26]:26s} | "+' '.join(f'{b:+.3f}({e:.3f})' for b, e in zip(r['bias'], r['bias_err']))+f" | {f(r['psd'])}")
    out('C. mean-light offset from the 4-run average (mag)')
    for r in rows: out(f"{r['name'][:26]:26s} | {f(r['mean'], '+6.3f')}")
if __name__ == '__main__':
    rng = np.random.default_rng(5); g = [('_ast1', sorted(rng.choice(256, 6, False).tolist())), ('_ast2', sorted(rng.choice(256, 6, False).tolist()))]
    for band in PSF:
        s = Scorer(g, band); print(band, g, 'stars per bin', np.histogram(s.m, EDG)[0], 'planted', sum(map(len, s.pl)))
        pair = lambda i, j: [np.stack([r[i], r[j]]) for r in s.ref]
        table([s.row('full, 4 single runs', s.ref, 1172), s.row('avg of 4', [r.mean(0)[None] for r in s.ref], 4688), s.row('avg of 2 (two pairs)', [np.stack([r[:2].mean(0), r[2:].mean(0)]) for r in s.ref], 2344)])
