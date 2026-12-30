"""unfold.py NITER   find the star list whose simulated sky, put through the rival's method, gives the real catalogue.
Fit half of the real frame only. Forward folding: each simulated detection is traced to its true star, and the number
of stars of that brightness and colour is multiplied by real/simulated detections at the measured brightness and colour."""
from score import *
import subprocess, json
GV, GC = np.arange(17, 28.01, .1), np.arange(-1.2, 2.61, .1); SCALE_N = np.array([.745, .9224]); rng = np.random.default_rng(3)
def draw(H, seed=0):
    """Star list from the density grid (numbers per 2048x2048), spread evenly inside each cell."""
    r = np.random.default_rng(seed); n = np.floor(H+r.random(H.shape)).astype(int); i, j = np.nonzero(n); k = n[i, j]; i, j = np.repeat(i, k), np.repeat(j, k)
    v = GV[i]+.1*r.random(len(i)); c = GC[j]+.1*r.random(len(i)); return np.c_[v+c, v].astype(np.float32)
def grid(L, w=None): return np.histogram2d(L[:, 1], L[:, 0]-L[:, 1], bins=(GV, GC), weights=w)[0]
MB = (np.arange(18.5, 24.61, .1), np.arange(-1.7, 2.71, .15))
def meas(cat, main):
    o = BANDS[1-BANDS.index(main)]; m = ZP[main]-2.5*np.log10(cat[:, 2]); q = ZP[o]-2.5*np.log10(np.maximum(cat[:, 3], SIG[o])); return m, (q-m)*(1 if main == "f555w" else -1)
def hess(m, c, w=None): return gaussian_filter(np.histogram2d(m, np.clip(c, -1.69, 2.69), bins=MB, weights=w)[0], .8, mode="constant")
def simulate(tag, L, faint, seeds, plant=False, extra={}):
    f = CACHE/f"list_{tag}.npy"; np.save(f, L); env = dict(os.environ, FAINT=f"{faint[0]},{faint[1]}", OMP_NUM_THREADS="1", **extra)
    P = [subprocess.Popen([sys.executable, str(HERE/"gen.py"), tag, "starfield", str(f), ",".join(map(str, seeds[i::2]))]+(["plant"] if plant else []), env=env, stdout=subprocess.DEVNULL) for i in (0, 1) if seeds[i::2]]
    [p.wait() for p in P]; return [dict(np.load(CACHE/f"{tag}_{s}.npz")) for s in seeds]
def compare(C, mask=0, R=None):
    """All count ratios real/sim on one half (mask 0 fit, 1 check, None whole frame)."""
    R = R or real_ast(); area = 2*len(C)*(1024/2048)**2 if mask is not None else len(C)*(1024/2048)**2; o = {}
    h = lambda c: np.ones(len(c), bool) if mask is None else half(c[:, 0], c[:, 1]) == mask
    for key, b in (("b", "f435w"), ("v", "f555w")):
        r = R[key]; o["rl_"+b] = counts(r, b, h(r))*area/sum(counts(c[key], b) for c in C)
        m = np.concatenate([mf_peaks(c["o_"+b], b) for c in C]); r = R["mf_"+b]; o["mf_"+b] = np.array([((r[:, 2] > k) & h(r)).sum()*area/(m[:, 2] > k).sum() for k in MF])
        T = np.concatenate([tiles(c["o_"+b]) for c in C]); im = rd(FILES[b][0]); t = tiles(im); y, x = np.divmod(np.arange(len(t)), 32); g = np.ones(len(t), bool) if mask is None else half(x*64, y*64) == mask
        o["psd_real_"+b], o["psd_sim_"+b] = psd(t[g]), psd(T); o["psd_"+b] = o["psd_real_"+b]/o["psd_sim_"+b]
    return o
def otf2(b, n=128):
    p = np.nan_to_num(fits.getdata(CODE/S0.PSFS[b]).astype(float)).squeeze(); q = np.zeros((n, n)); h, w = p.shape; q[:h, :w] = p/p.sum(); return abs(np.fft.fft2(q))**2, np.hypot(np.fft.fftfreq(n)[:, None], np.fft.fftfreq(n)[None])
def update(H, C, R):
    num = np.zeros(H.shape); den = np.zeros(H.shape); area = 2*len(C)*.25
    for key, b in (("v", "f555w"), ("b", "f435w")):
        r = R[key]; g = (half(r[:, 0], r[:, 1]) == 0) & (r[:, 2] > 4.5*SIG[b]); HR = hess(*meas(r[g], b))*area; HS = 0; S = []
        for c in C:
            q = c[key][c[key][:, 2] > 4.5*SIG[b]]; m = meas(q, b); HS = HS+hess(*m); t = c["truth"]; fl = 10**(-.4*t[:, 3 if b == "f555w" else 2]); T = cKDTree(t[:, :2]); l = T.query_ball_point(q[:, :2], 1.6); S.append((m, t[[a[np.argmax(fl[a])] if a else -1 for a in l]], np.array([len(a) > 0 for a in l])))
        ratio = (HR+1)/(HS+1)
        for (m, col), t, ok in S:
            i = np.clip(((m-MB[0][0])/.1).astype(int), 0, len(MB[0])-2); j = np.clip(((np.clip(col, -1.69, 2.69)-MB[1][0])/.15).astype(int), 0, len(MB[1])-2); w = ratio[i, j]
            num += grid(np.c_[t[ok, 2], t[ok, 3]], w[ok]); den += grid(np.c_[t[ok, 2], t[ok, 3]])
    s = 1.; num, den = gaussian_filter(num, s), gaussian_filter(den, s); f = (num+1.5)/(den+1.5)         # little evidence -> no change
    n = len(GV)-1; e = np.searchsorted(GV, 23.95); K = slice(np.searchsorted(GV, 23.45), e); edge = (f[K]*H[K]).sum()/H[K].sum(); f[e:] = 1.
    return f, edge
if __name__ == "__main__":
    n = int(sys.argv[1]); R = real_ast(); st = HERE/"unfold_state.npz"; np.set_printoptions(precision=2, suppress=True, linewidth=170)
    if st.exists(): z = np.load(st); H, faint, k0 = z["H"], z["faint"], int(z["k"])
    else:
        # start: old list, mixed with the real catalogue's own colours (fit half) wherever that catalogue is deep enough
        L = np.load(CODE/"m32_starlist.npy"); H = grid(L); r = R["v"]; r = r[(half(r[:, 0], r[:, 1]) == 0) & (r[:, 2] > 5*SIG["f555w"]) & (r[:, 3] > 2*SIG["f435w"])]; m, c = meas(r, "f555w")
        Q = 2*np.histogram2d(m, c, bins=(GV, GC))[0]; q = GV[:-1] < 23.95; Q[~q] = 0; G = gaussian_filter(H, (1, 1.5))
        H[q] = (.3*H+.2*G+.5*Q)[q]+.03*(GV[:-1, None] > 20)[q]; faint = np.array(S0.FAINT)*.5; k0 = 0
    for k in range(k0, k0+n):
        C = simulate(f"u{k}", draw(H, k), faint, [10*k+i for i in range(4)]); o = compare(C, 0, R)
        print(f"--- iteration {k}: stars {H.sum():.0f}, FAINT {faint.round(0)}, per mag from V=20: {[int(H[(GV[:-1]>=a-.01)&(GV[:-1]<a+.49)].sum()) for a in np.arange(20,26,.5)]}")
        for q in ("rl_f435w", "rl_f555w", "mf_f435w", "mf_f555w", "psd_f435w", "psd_f555w"): print(f"  {q:10s}", o[q])
        f, edge = update(H, C, R); H = H*np.clip(f, .2, 5)**.9; i = np.searchsorted(GV, 23.95); new = []
        # tail fainter than 23.95: keep its shape, follow the level reached just above the limit
        tail = np.clip(edge, .5, 2)**.5; H[i:] *= tail
        for b, B in enumerate(BANDS):       # unresolved light: set by the width of the faint side of the pixel histogram (median minus 5th percentile)
            im = rd(FILES[B][0]); y, x = np.indices(im.shape, sparse=True); w = lambda q: np.diff(np.percentile(q, (5, 50)))[0]; p = otf2(b)[0].mean()
            wr, ws = w(im[(x//512+y//512) % 2 == 0]), w(np.stack([c["o_"+B] for c in C])); print(f"  {B} median minus 5th percentile: real {wr:.1f} sim {ws:.1f}"); new.append(max(0., faint[b]+.7*(wr**2-ws**2)/1.645**2*A[B]**2/p))
        faint = np.array(new); print("  edge factor", round(edge, 3), "tail x", round(tail, 3), "new FAINT", faint.round(0), flush=True); np.savez(st, H=H, faint=faint, k=k+1)
        for s in range(4): (CACHE/f"u{k-2}_{10*(k-2)+s}.npz").unlink(missing_ok=True)
