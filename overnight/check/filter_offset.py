"""Shift between the two OBSERVED filters, measured the same way (phase of the cross spectrum, weighted) on the real frame and on simulated sky with OFFSET as is and zero.
Also the shift between the two PSF stamps themselves. Own code, not the simulator agent's."""
import sys, numpy as np, torch
sys.path[:0] = [sys.argv[1] if len(sys.argv) > 1 else "overnight/sim/new", "."]
import starfield as S
from rl_rival import FILES, rd
from scipy.optimize import least_squares
def shift(a, b, kmin=.02, kmax=.16, blk=128):
    """displacement (x, y) of a relative to b: a(r) = b(r - d)"""
    w = np.hanning(blk)[:, None]*np.hanning(blk); X = 0
    for i in range(0, a.shape[0]-blk+1, blk//2):
        for j in range(0, a.shape[1]-blk+1, blk//2):
            p, q = a[i:i+blk, j:j+blk], b[i:i+blk, j:j+blk]; p = np.minimum(p, np.percentile(p, 99)); q = np.minimum(q, np.percentile(q, 99))
            P, Q = np.fft.fft2((p-p.mean())*w), np.fft.fft2((q-q.mean())*w); X = X+P*Q.conj()
    u, v = np.fft.fftfreq(blk)[None], np.fft.fftfreq(blk)[:, None]; k = np.hypot(u, v); m = (k > kmin) & (k < kmax); U, V = np.broadcast_to(u, k.shape)[m], np.broadcast_to(v, k.shape)[m]; Z = X[m]; W = abs(Z)**.5
    return least_squares(lambda d: W*np.angle(Z*np.exp(2j*np.pi*(U*d[0]+V*d[1]))), [0, 0]).x
def test():
    r = np.random.default_rng(0); im = np.zeros((512, 512)); im[r.integers(0, 512, 9000), r.integers(0, 512, 9000)] = r.exponential(1, 9000); u, v = np.fft.fftfreq(512)[None], np.fft.fftfreq(512)[:, None]; g = np.exp(-2*(np.pi*1.2)**2*(u**2+v**2))
    b = np.fft.ifft2(np.fft.fft2(im)*g).real; a = np.fft.ifft2(np.fft.fft2(im)*g*np.exp(-2j*np.pi*(u*.144-v*.112))).real; print("self-test, put in (0.144, -0.112), read back", shift(a, b).round(3))
test()
for f in ("f435w", "f555w"):
    p = np.nan_to_num(rd(FILES[f][2])); y, x = np.indices(p.shape); cy, cx = np.unravel_index(p.argmax(), p.shape); print(f, "stamp", FILES[f][2], p.shape, "peak pixel", (cx, cy), "centroid - peak, r<6:", [round(float((p*(c-c0))[np.hypot(y-cy, x-cx) < 6].sum()/p[np.hypot(y-cy, x-cx) < 6].sum()), 3) for c, c0 in ((x, cx), (y, cy))])
R = [rd(FILES[f][0]).astype(float) for f in ("f435w", "f555w")]
for nm, c in (("whole", np.s_[:, :]), ("top", np.s_[:1024]), ("bottom", np.s_[1024:]), ("left", np.s_[:, :1024]), ("right", np.s_[:, 1024:])): print("real", nm, shift(R[0][c], R[1][c]).round(3))
for off in (S.OFFSET, (0., 0.)):
    S.OFFSET = off; e = []
    for s in (1, 2):
        g = S.StarField(patch=128, seed=s); 
        for _ in range(3): o = g.scenes(16, plain=True)[0].numpy(); a, b = (np.concatenate(o[:, i], 1) for i in (0, 1)); e.append(shift(a, b, blk=128) if False else np.mean([shift(o[k, 0], o[k, 1], blk=64) for k in range(16)], 0))
    print("simulated, OFFSET", off, np.mean(e, 0).round(3), "+-", (np.std(e, 0)/len(e)**.5).round(3))
print("real, same 64 px blocks, 128 px tiles", np.mean([shift(R[0][i:i+128, j:j+128], R[1][i:i+128, j:j+128], blk=64) for i in range(0, 2048, 256) for j in range(0, 2048, 256)], 0).round(3))
