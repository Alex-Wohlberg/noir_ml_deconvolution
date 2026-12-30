"""
sim_counts.py [FAINT_SCALE EXTRA]      does starfield.py contain as many stars as the real frames?

Counts peaks in the OBSERVED tiles (no deconvolution) after a matched filter:
image convolved with the PSF minus a wider ring, in units of the filter's noise.
Same code on real and simulated tiles. EXTRA multiplies the number of stars
fainter than F555W 22 (list magnitudes); FAINT_SCALE multiplies the variance of
the smooth unresolved starlight.
"""
import sys, numpy as np, torch
from scipy.ndimage import maximum_filter
import starfield as S
from rl_rival import FILES, rd
from astropy.io import fits
fs, ex = (float(q) for q in (sys.argv[1:3] if len(sys.argv) > 2 else (1, 1)))
S.FAINT = tuple(f*fs for f in S.FAINT); sf = S.StarField(seed=11)
if ex != 1:
    m = sf.mag; k = m[:, 1] > 22; n = int((ex-1)*k.sum()); add = m[k][torch.randint(0, int(k.sum()), (n,))]; sf.mag = torch.cat([m, add]); sf.density = len(sf.mag)/2048**2
    sf.ped = torch.zeros(2); o = sf.scenes(64, plain=True, noise=False)[0]; sf.ped = o.transpose(0, 1).reshape(2, -1).median(1).values-torch.tensor(S.SKY)
o = sf.scenes(256, plain=True)[0].numpy(); T = (5, 7, 10, 15, 30, 60, 100)
for b in (0, 1):
    r = rd(FILES[S.BANDS[b]][0])*S.SCALE[b]; r = r-np.median(r)+S.SKY[b]; r = np.stack([r[i:i+128, j:j+128] for i in range(0, 2048, 128) for j in range(0, 2048, 128)])
    p = np.nan_to_num(fits.getdata(S.PSFS[b]).astype(float)).squeeze(); p /= p.sum(); q = np.zeros((128, 128)); h, w = p.shape; c = min(h//2, 20); q[:2*c+1, :2*c+1] = p[h//2-c:h//2+c+1, w//2-c:w//2+c+1]; q = np.roll(q, (-c, -c), (0, 1)); F = np.fft.fft2(q)
    ky, kx = np.meshgrid(np.fft.fftfreq(128), np.fft.fftfreq(128), indexing="ij"); K = np.conj(F)*(1-np.exp(-2*(np.pi*4*np.hypot(ky, kx))**2)); s1 = S.NOISE[b]**.5*np.sqrt((abs(K)**2*((np.hypot(ky, kx) < S.VCUT) if b else 1)).mean()); g = np.real(np.fft.ifft2(K*F))[0, 0]
    N = {}
    for n, x in (("real", r), ("sim", o[:, b])): z = np.fft.ifft2(np.fft.fft2(x-np.median(x))*K).real/s1; e = z[:, 8:-8, 8:-8]; pk = (z >= maximum_filter(z, (0, 3, 3)))[:, 8:-8, 8:-8]; N[n] = np.array([(pk & (e > t)).sum() for t in T]); pw = S.psd(x[:, :64, :64]); N[n+"p"] = pw
    print(f"{S.BANDS[b]} peaks above {T} sigma: real {N['real']} sim {N['sim']} real/sim "+" ".join(f"{q:.2f}" for q in N["real"]/N["sim"])+"\n    power real/sim, low to high frequency: "+" ".join(f"{q:.2f}" for q in (N["realp"]/N["simp"])[:6]), flush=True)
