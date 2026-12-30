"""
noise_spectrum_gap.py

Is the real frame's extra noise CORRELATED (drizzle) or is it faint stars?

An autocorrelation on sky pixels cannot tell the two apart. A power spectrum
can: light that came through the telescope is multiplied by the PSF's MTF^2 and
dies at high spatial frequency, while pixel noise does not. White noise is flat
out there; drizzled noise keeps falling. So compare real and sim at
frequencies where the MTF has already killed the stars.

Usage: python noise_spectrum_gap.py
"""
import json
import numpy as np
from astropy.io import fits
D = "/home/alex/noir_ml/global/ml-decon/data/"
F = {"f435w": (D+"m32_sim/sim_f435w_conv.fits", D+"m32_l160/m32b_phase_v2ef.fits", "psf_m32_v2_centred.fits"),
     "f555w": (D+"m32_sim/sim_f555w_conv.fits", D+"m32_l640/m32v_phase_v2ef.fits", "psf_m32v_v2_centred.fits")}
n = 256; w = np.outer(np.hanning(n), np.hanning(n)); w /= np.sqrt((w**2).mean())
fy, fx = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing="ij"); k = np.hypot(fy, fx)
ed = np.arange(0, .72, .04); idx = np.digitize(k.ravel(), ed)
def ps(im):
    t = [im[a:a+n, b:b+n] for a in range(0, 2048-n+1, n) for b in range(0, 2048-n+1, n)]
    # median over tiles: robust to the tiles holding the few very bright stars
    p = np.median([np.abs(np.fft.fft2((x-np.median(x))*w))**2/n**2 for x in t], 0)
    return np.array([p.ravel()[idx == i].mean() for i in range(1, len(ed))])
out = {}
for b, (s, r, p) in F.items():
    S, R = [np.nan_to_num(fits.getdata(f).astype(float))[:2048, :2048] for f in (s, r)]
    psf = fits.getdata(p).astype(float); psf /= psf.sum()
    m = np.abs(np.fft.fft2(psf, (n, n)))**2
    m = np.array([m.ravel()[idx == i].mean() for i in range(1, len(ed))])
    a, c = ps(S), ps(R); out[b] = dict(k=ed[:-1].tolist(), sim=a.tolist(), real=c.tolist(), mtf2=m.tolist())
    print(f"\n{b}   k(cyc/px)  MTF^2     P_sim      P_real    real/sim  sqrt(P_sim) sqrt(P_real)")
    for q in range(len(a)):
        print(f"        {ed[q]:.2f}-{ed[q]+.04:.2f}  {m[q]:.1e} {a[q]:10.0f} {c[q]:10.0f}  {c[q]/a[q]:6.2f}   {a[q]**.5:7.1f} {c[q]**.5:7.1f}")
json.dump(out, open("faint_audit_out/noise_spectrum.json", "w"))
