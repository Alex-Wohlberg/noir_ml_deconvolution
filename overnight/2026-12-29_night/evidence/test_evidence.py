"""Known-answer tests of evidence.py. Run: python -B test_evidence.py"""
import time, numpy as np, evidence as V
from scipy.ndimage import maximum_filter
rng = np.random.default_rng(3); BIG, OFF, H = 128, 38, 52; SD = V.SD; sky = V.SKY; T0 = time.time()
def scene(st, noise=0., n=BIG, conf=None):
    """st: x, y (in the central patch), f435, f555 -> observed n x n, by Fourier shift of the raw PSF files (independent of evidence.stamps). noise: photon noise; conf: faint unresolved light."""
    out = []; u, v = np.fft.fftfreq(n)[:, None], np.fft.fftfreq(n)[None]; g = rng.normal(size=(2, n, n)); g[1] = V.RHO*g[0]+(1-V.RHO**2)**.5*g[1]
    for b in (0, 1):
        F = np.zeros((n, n), complex)
        for a in st: F += a[2+b]*np.exp(-2j*np.pi*(u*(a[1]+OFF)+v*(a[0]+OFF)))
        if conf if conf is not None else noise: F += np.fft.fft2(g[b])*V.CONF[b]**.5
        p = np.nan_to_num(V.S.fits.getdata(V.MY/V.S.PSFS[b]).astype(float)).squeeze(); q = np.zeros((n, n)); q[:31, :31] = p/p.sum(); im = np.fft.ifft2(F*np.fft.fft2(np.roll(q, (-15, -15), (0, 1)))).real+sky[b]
        z = im+noise*rng.normal(size=im.shape)*np.sqrt(np.maximum(V.NOISE[b]+V.SLOPE[b]*(im-V.SKY[b]), .4*V.NOISE[b])); out.append(np.fft.ifft2(np.fft.fft2(z)*(np.hypot(u, v) < V.S.VCUT)).real if b else z)
    return np.stack(out)
def go(obs, st, **o):
    o = {**V.OPT, **o}; z, iv = V.whiten(obs, o); c = np.s_[:, OFF:OFF+H, OFF:OFF+H]; return V.Patch(z[c], iv[c], st[:, 0], st[:, 1], st[:, 2:4], o).run(8, 44)
sn = lambda s: s*SD; lone = lambda x, y, s: np.r_[x, y, sn(s)]; none = np.zeros((0, 4))
show = lambda p: "  ".join(f"({a:.2f},{b:.2f}) S/N {f[0]/SD[0]:.1f}/{f[1]/SD[1]:.1f}{' ADDED' if n else ''} E {e:.1f}" for a, b, f, n, e in zip(p.x, p.y, p.f, p.new, p.E))
if __name__ == "__main__":
    a = np.r_[25.3, 26.8, 1e5, 0]; b = np.r_[25.3, 26.8, 0, 1e5]; o = V.OPT; m = [V.whiten(scene([q])-sky[:, None, None], o)[0][:, OFF:OFF+H, OFF:OFF+H] for q in (a, b)]; T = V.stamps(a[:1], a[1:2], H, H)
    print("1. template against an independent Fourier rendering put through the whitening, star at (25.3, 26.8), worst pixel / peak:", [f"{abs(t[0][0]*1e5-q).max()/abs(q).max():.1e}" for t, q in ((T[0], m[0][0]), (T[1], m[0][1]), (T[2], m[1][1]))])
    st = np.stack([lone(*q) for q in ((15.2, 14.7, 40), (18.4, 16.1, 12), (30.6, 31.1, 200), (33.0, 28.4, 25), (22, 35.5, 8), (38.2, 20.3, 60))]); s0 = st.copy(); s0[:, :2] += rng.normal(size=(6, 2))*.3; s0[:, 2:] *= .7; p = go(scene(st), s0); print("2. noiseless scene of 6: worst position error", f"{np.hypot(p.x[:6]-st[:, 0], p.y[:6]-st[:, 1]).max():.4f} px, worst light error {abs(p.f[:6]/st[:, 2:]-1).max():.4f}, added {p.new.sum()}", flush=True)
    for d0, s in ((2.5, 30), (2.5, 15), (1.5, 30), (2.5, 8)):
        ok, two, err = 0, 0, []
        for k in range(60):
            a = rng.uniform(0, np.pi); c = 26+rng.uniform(-.5, .5, 2); d = d0/2*np.array([np.cos(a), np.sin(a)]); st = np.stack([np.r_[c+d, sn(s)], np.r_[c-d, sn(s)]]); p = go(scene(st, 1), np.r_[c, sn(1.7*s)][None]); q = np.c_[p.x, p.y]; n = np.hypot(*(q-c).T) < 4; e = [np.hypot(*(q-t).T) for t in st[:, :2]]; good = n.sum() == 2 and e[0].argmin() != e[1].argmin() and max(e[0].min(), e[1].min()) < .5; ok += good; two += n.sum() == 2; err += [z.min() for z in e] if good else []
            if k == 0 and d0 == 2.5: print("   ", st[:, :2].round(2).tolist(), "->", show(p))
        print(f"3. pair {d0} px apart, S/N {s} each, ONE start, 60 trials: exactly two stars {two}, both within 0.5 px {ok}, median position error {np.median(err) if err else np.nan:.3f} px", flush=True)
    for s in (10, 30, 100, 300, 1000): n = sum(go(scene([lone(26+rng.uniform(-.5, .5), 26.2, s)], 1), lone(26, 26, .8*s)[None]).new.sum() for _ in range(60)); print(f"4. isolated star S/N {s}, 60 trials: false additions {n}", flush=True)
    n = 1024; z, _ = V.whiten(scene([], 1, n), o); w = [np.zeros((n, n)) for _ in range(3)]; [q.__setitem__(np.s_[:63, :63], t[0][0]) for q, t in zip(w, V.stamps(np.array([31.]), np.array([31.]), 63, 63))]; F = [np.fft.fft2(np.roll(q, (-31, -31), (0, 1))).conj() for q in w]; Z = np.fft.fft2(z); g = np.fft.ifft2(Z[0]*F[0]+Z[1]*F[1]).real, np.fft.ifft2(Z[1]*F[2]).real
    s2 = [np.sum(q*q) for q in w]; e2 = V.pair((s2[0]+s2[1], s2[2]), (w[1]*w[2]).sum(), g)[0]; pk = e2 >= maximum_filter(e2, 5); NP = 150; print("   whitened noise, variance per channel (1; F555W channel holds only the frequencies below its cut-off:", f"{np.pi*V.S.VCUT**2:.3f}):", z.var((1, 2)).round(3))
    for T in (3., 3.5, 4.): n = sum(go(scene([], 1), none, T_add=T, T_keep=T).new.sum() for _ in range(NP)); print(f"5. empty sky, noise and unresolved light, T_add {T}: {n} false in {NP} patches = {n/NP/42**2*1024**2:.0f} per 1024 px field; expected from matched filters {(pk & (e2 > T*T)).sum()}", flush=True)
    print(f"{time.time()-T0:.0f} s")
