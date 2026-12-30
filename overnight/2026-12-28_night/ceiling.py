"""ceiling.py [FIELD.npz]   task 4: how deep could the both-filter list go? Simulated field with known stars (paper_benchmark/cache/field.npz, corrected star list; home ground).
Best case: positions of all true stars brighter than F555W 25 are GIVEN; only their light is fitted (true PSF, non-negative least squares). Compared with the small network and Lucy-Richardson
on lists of equal length. A method that must also find the stars cannot be expected to beat this by much, so it is a practical ceiling, not a strict bound."""
import sys; sys.dont_write_bytecode = True; from pathlib import Path; H0 = Path(__file__).resolve().parent; MY = H0.parents[1]; sys.path[:0] = [str(MY/"overnight/sim"), str(MY), str(MY/"overnight/arch_v2")]
from simlib import *; import scipy.sparse as sp, torch, ab_net as M, lists as LL; S0 = M.S0; torch.set_num_threads(1); src = sys.argv[1] if len(sys.argv) > 1 else "paper_benchmark/cache/field.npz"; F = np.load(src); P = F["obs"].shape[-1]; SD = S0.SIGMA_DET; ZPn = [float(np.median(F["v"]+2.5*np.log10(F["f"])))]
x, y, v, b = (F[k].astype(float) for k in ("x", "y", "v", "b")); ZPv = ZPn[0]; k = v < 25; fx, fy = x[k], y[k]; n = k.sum(); print(n, "stars fitted,", P, "px")
def design(i):
    q = np.nan_to_num(S0.fits.getdata(MY/S0.PSFS[i]).astype(float)).squeeze(); q /= q.sum(); h, w = q.shape; R = 20; big = np.zeros((h+16, w+16)); big[8:8+h, 8:8+w] = q; Fq = np.fft.fft2(big); u, t = np.fft.fftfreq(h+16)[:, None], np.fft.fftfreq(w+16)[None]; cy, cx = h//2+8, w//2+8
    ix, iy = np.floor(fx+.5).astype(int), np.floor(fy+.5).astype(int); px, py = np.rint((fx-ix)*4).astype(int), np.rint((fy-iy)*4).astype(int); dy, dx = np.mgrid[-R:R+1, -R:R+1]; r_, c_, d_ = [], [], []
    for a in np.unique(px):
        for e in np.unique(py):
            m = np.flatnonzero((px == a) & (py == e))
            if len(m) == 0: continue
            st = np.fft.ifft2(Fq*np.exp(-2j*np.pi*(u*e/4+t*a/4))).real[cy-R:cy+R+1, cx-R:cx+R+1].ravel(); Y, X = iy[m][:, None]+dy.ravel(), ix[m][:, None]+dx.ravel(); ok = (Y >= 0) & (Y < P) & (X >= 0) & (X < P); r_.append((Y*P+X)[ok]); c_.append(np.broadcast_to(m[:, None], Y.shape)[ok]); d_.append(np.broadcast_to(st, Y.shape)[ok].astype(np.float32))
    return sp.csr_matrix((np.concatenate(d_), (np.concatenate(r_), np.concatenate(c_))), shape=(P*P, n), dtype=np.float32)
def nnls(A, o, it=300):
    """accelerated projected gradient, with a free constant sky"""
    At = A.T.tocsr(); o = o.ravel().astype(np.float32); s = np.median(o); q = np.ones(n, np.float32)
    for _ in range(20): q = At@(A@q); L = np.linalg.norm(q); q /= L
    f = np.zeros(n, np.float32); z = f; t = 1.
    for j in range(it):
        r = o-A@z; s = r.mean(); g = np.maximum(z+(At@(r-s))/L, 0); t2 = (1+(1+4*t*t)**.5)/2; z = g+(t-1)/t2*(g-f); f, t = g, t2
    return f, (o-A@f-s).reshape(P, P), s
flux = {}
for i in (0, 1): A = design(i); f, r, s = nnls(A, F["obs"][i]); flux[i] = f; print(BANDS[i], "residual rms", round(float(r.std()), 1), "noise at the median level", round(S0.NOISE[i]**.5, 1), "sky", round(float(s), 1), flush=True); del A
def desky(im): B = 128; o = im.astype(float).copy(); from benchmark_eval import sky_stats as ss; [o.__setitem__((slice(i, i+B), slice(j, j+B)), o[i:i+B, j:j+B]-ss(o[i:i+B, j:j+B])[0]) for i in range(0, P, B) for j in range(0, P, B)]; return o
def cat(im): q = LL.peaks(desky(im[1]), .7); i = np.rint(q["p"]).astype(int).clip(0, P-1); fb = 9*uniform_filter(desky(im[0]), 3)[i[:, 1], i[:, 0]]; g = q["f"] > 0; return dict(p=q["p"][g], fv=q["f"][g], fb=fb[g])
def net(name):
    c = torch.load(CACHE/f"ab_{name}.pt" if name.startswith("new") else H0/f"nets/{name}.pt", weights_only=False); q = M.Net(48 if name.startswith("wide") else 24); q.load_state_dict(c["e"]); o = []
    with torch.no_grad():
        X = M.filters(torch.tensor(F["obs"][None], dtype=torch.float32))
        for i in range(0, P, 256): a, e = max(0, i-24), min(P, i+280); o.append(M.flux(q(X[:, :, a:e]))[0, :, i-a:i-a+256])
    o = torch.cat(o, 1).numpy(); return np.stack([o[i]*SD[i] for i in (0, 1)])
rv = lambda i: rl(np.pad(F["obs"][i].astype(np.float32), 32, mode="reflect"), (lambda p: p/p.sum())(np.nan_to_num(S0.fits.getdata(MY/S0.PSFS[i]).astype(float)).squeeze()), (160, 640)[i])[32:-32, 32:-32]
C = {"best case": dict(p=np.c_[fx, fy], fv=flux[1], fb=flux[0])}
nets = [f for f in ("new_1", "base_2", "wide_1", "wide_2") if f == "new_1" or (H0/f"nets/{f}.pt").exists()]
im = {f: net(f) for f in nets}; C["small x2"] = cat((im["new_1"]+im["base_2"])/2); C["wide x2"] = cat((im["wide_1"]+im["wide_2"])/2); C["rival"] = cat(np.stack([rv(0), rv(1)]))
e0 = 16; ins = lambda p: np.all((p > e0) & (p < P-1-e0), 1); T = np.c_[x, y]; area = (P-2*e0)**2/(2048**2*(120/128)**2)
def score(c, how, N, shift=0):
    sn = c["fv"]/SD[1] if how == "v" else np.minimum(c["fv"]/SD[1], c["fb"]/SD[0]); q = ins(c["p"]); th = np.sort(sn[q])[-N]; q = np.flatnonzero(q & (sn >= th)); p = c["p"][q]; mv = ZPv-2.5*np.log10(np.maximum(c["fv"][q], 1e-3)); g = T+shift; g = e0+(g-e0) % (P-2*e0-1) if shift else g; m = np.flatnonzero((v > 20) & (v < 26)); m = m[np.argsort(v[m])]; tr = cKDTree(p); used = np.zeros(len(p), bool); hit = np.zeros(len(v), bool)
    near = tr.query_ball_point(p, 0.0); br = (v > 20) & (v < 22); d, j = tr.query(T[br]); zp = np.median((mv[j]-v[br])[d < 1])
    for a, L in zip(m, tr.query_ball_point(g[m], 1.5)):
        L = [l for l in L if not used[l] and abs(mv[l]-zp-v[a]) < 1]
        if L: l = min(L, key=lambda l: np.hypot(*(p[l]-g[a]))); used[l] = hit[a] = True
    return hit, th
I = ins(T); bins = [(21, 22), (22, 22.5), (22.5, 23), (23, 23.5), (23.5, 24), (22.5, 24)]
for nm, (how, N) in {"F555W, 7 sigma": ("v", 30471), "F555W, 5 sigma": ("v", 48585), "both filters, 7 sigma": ("vb", 17527), "both filters, 5 sigma": ("vb", 26542)}.items():
    N = int(N*area); print(f"\n{nm}, {N} sources"); print("  "+" "*10+"  ".join(f"{a}-{c}" for a, c in bins)+"   blue / red at 22.5-24")
    for a, c in C.items():
        h, th = score(c, how, N); f, _ = score(c, how, N, 41.3); g = lambda m: 100*(h[m].mean()-f[m].mean())/(1-f[m].mean()); z = I & (v >= 22.5) & (v < 24); print(f"  {a:10s}"+"  ".join(f"{g(I & (v >= l) & (v < u)):7.1f}" for l, u in bins)+f"   {g(z & (b-v < .3)):.1f} / {g(z & (b-v >= .3)):.1f}   cut S/N {th:.1f}")
