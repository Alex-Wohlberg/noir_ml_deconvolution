"""Where the calls go and how much the data can still move the image, for the production schedule."""
from solve_lib import *
sc = schedule(450); rho = np.array([r for r, _, _ in sc]); t = np.array([a for _, a, _ in sc]); n = np.array([len(g) for *_, g in sc])
K2 = {b: np.fft.fftshift((lambda K: (K.conj()*K).real)(make_otf(load_kernel(str(MY/PSF[b])), (128, 128), 'cpu')).numpy(), 0) for b in PSF}
print('total calls', n.sum(), ' previous claims: 1800 = 4 x 450')
for lo, hi in ((100, 188), (50, 99), (25, 49), (10, 24), (3, 9), (2, 2), (1, 1)):
    q = (t >= lo) & (t <= hi); k = np.flatnonzero(q); print(f't {lo:3d}-{hi:3d}: iterations {k[0]:3d}-{k[-1]:3d} ({q.sum():3d}), calls {n[q].sum():4d} ({n[q].sum()/n.sum():.0%}), noise per step on a bright pixel {SIG[lo]*10.377*1.0857:.2f}-{SIG[hi]*10.377*1.0857:.2f} mag')
for K in (100, 120, 140, 150, 160, 180, 200, 250): print(f'after iteration {K}: remaining data steps, summed 1/rho = {np.sum(1/rho[K:]):.4f} of one full correction (at MTF 1); calls spent after it {n[K:].sum()} ({n[K:].sum()/n.sum():.0%})')
fy = np.abs(np.fft.fftshift(np.fft.fftfreq(128)))[:, None]; fx = np.fft.rfftfreq(128)[None]; f = np.hypot(fy, fx)
for b in PSF: print(b, 'MTF^2 at 0.05 .1 .15 .2 .25 .3 .4 cycles/px:', ' '.join(f'{K2[b][abs(f-v)<.01].mean():.1e}' for v in (.05, .1, .15, .2, .25, .3, .4)))
