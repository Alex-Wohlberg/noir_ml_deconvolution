"""test_ge.py: known answers for evi.py, for five image sets. Scenes are drawn by Fourier shift of the PSF arrays, independent of evi's own templates."""
import time; from common import *; T0 = time.time()
rng = np.random.default_rng(31); BIG, OFF, H = 128, 38, 52; FA = np.array(S.FAINT); RHO = .95; say = lambda *a: print(*a, flush=True); bad = []; ok = lambda c, t: (say(("PASS " if c else "FAIL ")+t), bad.append(t) if not c else 0)
def scene(m, st, noise=0., n=BIG, conf=None):
    out = []; u, v = np.fft.fftfreq(n)[:, None], np.fft.fftfreq(n)[None]; g = rng.normal(size=(2, n, n)); g[1] = RHO*g[0]+(1-RHO**2)**.5*g[1]
    for b in (0, 1):
        F = np.zeros((n, n), complex)
        for a in st: F += a[2+b]*np.exp(-2j*np.pi*(u*(a[1]+OFF)+v*(a[0]+OFF)))
        if noise if conf is None else conf: F += np.fft.fft2(g[b])*FA[b]**.5
        q = np.zeros((n, n)); q[:SIZE, :SIZE] = m.psf[b]; im = np.fft.ifft2(F*np.fft.fft2(np.roll(q, (-(SIZE//2),)*2, (0, 1)))).real; z = im+noise*rng.normal(size=im.shape)*np.sqrt(np.maximum(m.noise[b]+m.slope[b]*im, .4*m.noise[b])); out.append(np.fft.ifft2(np.fft.fft2(z)*(np.hypot(u, v) < m.cut[b])).real)
    return np.stack(out)
def go(m, obs, st, **o):
    o = {**evi.OPT, "eps": 0., **o}; z, iv = m.whiten(obs, o["eps"], np.zeros(2)); c = np.s_[:, OFF:OFF+H, OFF:OFF+H]; return evi.Patch(z[c], iv[c], st[:, 0], st[:, 1], st[:, 2:4], o, m).run(8, 44)
SETS = {"size 0.85": nominal(.85), "size 1.0": nominal(1.), "size 1.2": nominal(1.2), "noise x0.25": ImageSet(noise=(.25, .25)), "noise x4": ImageSet(noise=(4., 4.))}
for name, q in SETS.items():
    m = model(q).set(FA, RHO); SD = m.SD; lone = lambda x, y, s: np.r_[x, y, s*SD]; none = np.zeros((0, 4)); say(f"\n{name}: S/N 1 = {SD.round(0)} counts")
    a = np.r_[25.3, 26.8, 1e5, 0]; b = np.r_[25.3, 26.8, 0, 1e5]; w = [m.whiten(scene(m, [q]), 0., np.zeros(2))[0][:, OFF:OFF+H, OFF:OFF+H] for q in (a, b)]; T = m.stamps(a[:1], a[1:2], H, H); e = [abs(t[0][0]*1e5-x).max()/abs(x).max() for t, x in ((T[0], w[0][0]), (T[1], w[0][1]), (T[2], w[1][1]))]; ok(max(e) < .01, f"template against Fourier rendering, worst pixel / peak {max(e):.1e}")
    st = np.stack([lone(*z) for z in ((15.2, 14.7, 40), (18.4, 16.1, 12), (30.6, 31.1, 200), (33.0, 28.4, 25), (22, 35.5, 8), (38.2, 20.3, 60))]); s0 = st.copy(); s0[:, :2] += rng.normal(size=(6, 2))*.3; s0[:, 2:] *= .7; p = go(m, scene(m, st), s0); d = np.hypot(p.x[:6]-st[:, 0], p.y[:6]-st[:, 1]).max(); l = abs(p.f[:6]/st[:, 2:]-1).max(); N6 = np.linalg.inv(p.system(p.stamps(), p.cost(p.stamps())[0])[0]); n6 = len(p.x); er = np.sqrt((np.diag(N6)[:6]+np.diag(N6)[n6:n6+6])/2); d = (np.hypot(p.x[:6]-st[:, 0], p.y[:6]-st[:, 1])/er).max(); l = abs(p.f[:6]/st[:, 2:]-1).max(); ok(d < 1 and l < .02 and p.new.sum() == 0, f"noiseless scene of 6 started 0.3 px off: worst place error {d:.2f} of its own statistical error, worst light {100*l:.2f}%, added {p.new.sum()}")
    t = []
    for d0, s in ((2.5, 30), (2.5, 15), (1.5, 30)):
        n = 0
        for _ in range(40): an = rng.uniform(0, np.pi); c = 26+rng.uniform(-.5, .5, 2); d = d0/2*np.array([np.cos(an), np.sin(an)]); st = np.stack([np.r_[c+d, s*SD], np.r_[c-d, s*SD]]); p = go(m, scene(m, st, 1), np.r_[c, 1.7*s*SD][None]); z = np.c_[p.x, p.y]; e = [np.hypot(*(z-x).T) for x in st[:, :2]]; n += (np.hypot(*(z-c).T) < 4).sum() == 2 and e[0].argmin() != e[1].argmin() and max(e[0].min(), e[1].min()) < .5
        t.append(f"{d0} px, S/N {s}: {n}/40")
    say("     blended pair from ONE start, both found within 0.5 px: "+"   ".join(t))
    iso = {}
    for s_ in (10, 100, 1000): P_ = [go(m, scene(m, [lone(26+rng.uniform(-.5, .5), 26.2, s_)], 1), lone(26, 26, .8*s_)[None], T_add=4., T_keep=4., eps=.03) for _ in range(40)]; iso[s_] = sum(q.new.sum() for q in P_), sum((q.new & (q.E > 5)).sum() for q in P_), sum((q.new & (np.hypot(q.x-26, q.y-26) < 5)).sum() for q in P_)
    N = 1024; z, _ = m.whiten(scene(m, [], 1, N), 0., np.zeros(2)); va = z.var((1, 2)); fr = np.array([min(1, np.pi*c*c) if c < .5 else 1. for c in m.cut]); ok(bool((abs(va/fr-1) < .03).all()), f"whitened noise variance / expected {np.round(va/fr, 3)}")
    w = [np.zeros((N, N)) for _ in range(3)]; [q.__setitem__(np.s_[:63, :63], t[0][0]) for q, t in zip(w, m.stamps(np.array([31.]), np.array([31.]), 63, 63))]; F = [np.fft.fft2(np.roll(q, (-31, -31), (0, 1))).conj() for q in w]; Z = np.fft.fft2(z); g = np.fft.ifft2(Z[0]*F[0]+Z[1]*F[1]).real, np.fft.ifft2(Z[1]*F[2]).real; s2 = [np.sum(q*q) for q in w]; e2 = evi.pair((s2[0]+s2[1], s2[2]), (w[1]*w[2]).sum(), g)[0]; pk = e2 >= VS.maximum_filter(e2, 5)
    x4, x5 = ((pk & (e2 > t*t)).sum()*42**2/N**2*40 for t in (4, 5)); ok(all(a <= x4+3*x4**.5 and b <= x5+3 for a, b, _ in iso.values()), "isolated star, 40 trials, false additions above E 4, above E 5, within 5 px: "+"  ".join(f"S/N {k}: {tuple(int(q) for q in v)}" for k, v in iso.items())+f"; empty sky alone gives {x4:.1f}, {x5:.1f}, {x4*78/1764:.1f}")
    n = sum(go(m, scene(m, [], 1), none).new.sum() for _ in range(80)); k = n/80/42**2*N**2; x = (pk & (e2 > 9)).sum(); ok(.6 < k/x < 1.4, f"empty sky with unresolved light, T_add 3: {k:.0f} false per 1024 px field, matched filter expects {x}")
    E = evi.estimate([(scene(m, [], 1, 544), np.zeros((0, 2)), np.zeros((0, 2)))], model(q)); ok(bool((abs(np.log(E.V/FA)) < .35).all()) and abs(E.rho-RHO) < .06, f"unresolved light measured on an empty field: V / truth {np.round(E.V/FA, 2)}, correlation {E.rho:.3f} (truth {RHO})")
say(f"\n{'ALL PASS' if not bad else 'FAILED: '+str(bad)}   {time.time()-T0:.0f} s")
