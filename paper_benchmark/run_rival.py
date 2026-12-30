from common import *
from rl_rival import rl, rd, recipe_psf
from astropy.stats import sigma_clipped_stats as cs
from scipy.signal import fftconvolve
p = rd("psf_m32v_v2_centred.fits"); p /= p.sum(); o = F["obs"][1].astype(float)
_, x = next(rl(np.pad(o, 32, mode="reflect"), p, [640])); x = x[32:-32, 32:-32]; np.save(H/"cache/rival.npy", x)
m = fftconvolve(np.pad(x, 32, mode="reflect"), p, mode="same")[32:-32, 32:-32]; c = np.median(o-m); r = cs(x, sigma=3, maxiters=5)[1]; print("constant", c, "clipped median of rival image", r, "-> solver sky", c+r, " (true smooth sky", F["sky"][1], ")"); np.save(H/"cache/sky.npy", c+r)
