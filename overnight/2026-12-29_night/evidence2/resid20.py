"""psf2d.py: the PSF error as a small 2-D image per filter, from fairly isolated bright stars (S/N 60-800, neighbours within 8 px together below 15%).
Each star and its neighbours (the network's list, NOTHING added) are fitted jointly in both filters with one position; what is left in the raw image is moved
to the star's centre, divided by its light and averaged (weights: signal over noise; pixels beyond 4 sigma left out). The average is smoothed by a Wiener filter
whose signal is the power that two halves of the stars have IN COMMON, tapered to zero between 7 and 11 px, added to the PSF, and the whole is repeated.
   psf2d.py real|sim     writes psf2d_{real,sim}_{A,B,all}.npz; prints how well the correction of half A explains the stars of half B.  sim = control: the PSF is exact there."""
import sys, numpy as np, evidence as V, realscore as R; from scipy.ndimage import shift; from scipy.spatial import cKDTree; from multiprocessing import get_context
src = sys.argv[1]; HERE = R.Path(V.__file__).resolve().parent; h, r = 22, 15; yy, xx = np.mgrid[-r:r+1, -r:r+1]; rr = np.hypot(yy, xx); TAP = np.clip((11-rr)/4, 0, 1); TAP = .5-.5*np.cos(np.pi*TAP)
if src == "real": obs = R.observed(0); net = R.netmap(0)*np.array(R.SC)[:, None, None]
else: obs = np.load(V.MY/"paper_benchmark/cache/field.npz")["obs"].astype(float); net = np.load(R.W/"desk_field.npy").astype(float)
p, f = V.peaks(net); k = f[:, 1] > V.SD[1]; p, f = p[k], np.maximum(f[k], .1*V.SD); s = f[:, 1]/V.SD[1]; H = obs.shape[-1]; L = cKDTree(p).query_ball_point(p, 8)
G = np.array([i for i in np.flatnonzero((s > 20) & (s < 800)) if np.all((p[i] > 40) & (p[i] < H-41)) and sum(s[q] for q in L[i] if q != i) < (.15 if s[i] > 60 else .25)*s[i]]); half = np.random.default_rng(0).permutation(len(G)) % 2
REG = np.load(HERE/"registration.npz")["map"] if src == "real" else np.zeros((2, 64, 64))
def one(i):
    """residual of star i, centred, per unit light, and its error per pixel at the centre, for both filters"""
    x0, y0 = np.rint(p[i]).astype(int); c = np.s_[:, y0-h:y0+h+1, x0-h:x0+h+1]; ins = np.flatnonzero((abs(p-[x0, y0]) < h+.5).all(1)); P = V.Patch(Zz[c], IV[c], p[ins, 0]-x0+h, p[ins, 1]-y0+h, f[ins], {**O, "off": tuple(REG[:, y0//16, x0//16])}); P.fit(12); j = int(np.flatnonzero(ins == i)[0])
    raw = V.stamps(P.x, P.y, 2*h+1, 2*h+1, (1e-9, O["psf"]), P.o["off"]); out = []
    for b, q in ((0, 0), (1, 2)):
        T = raw[q][0]*V.NOISE[b]**.5; o = obs[c][b]; e = o-np.tensordot(P.f[:, b], T, 1); t = T[j].ravel()/T[j].max(); m = np.hypot(*np.mgrid[-h:h+1, -h:h+1]).ravel() < 9; e = e.ravel(); A = np.stack([t, np.ones(t.size)], 1); e = (e-A@np.linalg.lstsq(A[m], e[m], rcond=None)[0]).reshape(o.shape)      # its light and sky are free
        e = shift(e, (h-P.y[j], h-P.x[j]), order=5, mode="nearest")[h-r:h+r+1, h-r:h+r+1]; out.append((e/P.f[j, b], np.sqrt(V.NOISE[b]+V.SLOPE[b]*np.maximum(o[h, h]-V.SKY[b], 0))/P.f[j, b]))
    return np.stack([a for a, _ in out]), np.array([a for _, a in out])
def residuals(psf):
    global O, Zz, IV; O = {**V.OPT, "psf": psf}; Zz, IV = V.whiten(obs, O)
    with get_context("fork").Pool(2) as q: z = q.map(one, G, chunksize=8)
    return np.stack([a for a, _ in z]), np.stack([a for _, a in z])
def mean(E, S):
    """weighted mean over stars with outlying pixels left out -> (2,31,31) and its error"""
    w = 1/(S**2+.003**2)[:, :, None, None]; m = np.median(E, 0); sc = 1.48*np.median(abs(E-m), 0); g = (abs(E-m) < 4*sc)*w; a = (g*E).sum(0)/g.sum(0); return a, np.sqrt((g**2*(E-a)**2).sum(0))/g.sum(0)
def smooth(E, S, ids):
    """Wiener-smoothed, tapered mean; power common to two halves of `ids` = signal"""
    a, b = ids[::2], ids[1::2]; ft = lambda q: np.fft.fft2(q*TAP); A, B = ft(mean(E[a], S[a])[0]), ft(mean(E[b], S[b])[0]); M = ft(mean(E[ids], S[ids])[0]); k = np.hypot(np.fft.fftfreq(31)[:, None], np.fft.fftfreq(31)[None]); W = np.zeros_like(k); out = []
    for q in (0, 1):
        for lo in np.arange(0, .72, .05): m = (k >= lo) & (k < lo+.05); W[m] = np.clip((A[q]*B[q].conj()).real[m].mean()/(abs(M[q])**2)[m].mean(), 0, 1) if m.any() else 0
        out.append(np.fft.ifft2(M[q]*W).real*TAP); wien[q] = W[0, :8].round(2)
    return np.stack(out)
wien = {}
def report(nm, E, S, ids):
    m, e = mean(E[ids], S[ids]); pk = [V.PSF[b].max() for b in (0, 1)]; w = rr < 6; t = []
    for b in (0, 1): z = m[b]/pk[b]*100; t.append(f"{'F435W F555W'.split()[b]} rms {np.sqrt(np.mean(z[w]**2)):.2f} (noise {np.sqrt(np.mean((e[b][w]/pk[b]*100)**2)):.2f}) right-left {z[r-1:r+2, r+1:r+4].mean()-z[r-1:r+2, r-3:r].mean():+.2f} centre row {' '.join(f'{q:+.1f}' for q in z[r, r-5:r+6])}")
    print(f"{nm}, {len(ids)} stars, % of peak, r < 6 px: "+" | ".join(t), flush=True)
E, S = residuals("psf2d_real_all.npz"); np.savez(HERE/"work/resid20.npz", E=E, S=S, p=p[G], s=s[G]); sys.exit()
for nm, ids in (("A", np.flatnonzero(half == 0)), ("all", np.arange(len(G)))):
    D = np.zeros((2, 63, 63)); E, S = E0, S0
    for it in range(3):
        D[:, 16:47, 16:47] += smooth(E, S, ids); fn = f"work/tmp_{src}_{nm}_{it}.npz"; np.savez(HERE/fn, D=D); E, S = residuals(fn); report(f"after round {it+1} from {nm}, seen on {'half B' if nm == 'A' else 'all'}", E, S, np.flatnonzero(half == 1) if nm == "A" else ids)
    np.savez(HERE/f"psf2d_{src}_{nm}.npz", D=D); print("  correction, % of peak: largest", [(100*abs(D[b]).max()/V.PSF[b].max()).round(2) for b in (0, 1)], "sum of light", D.sum((1, 2)).round(4), "Wiener weights by frequency", wien[1], flush=True)
