"""
ast_make.py

Artificial-star frames: real M32 frames plus stars of KNOWN position, F555W
magnitude and colour, so depth can be measured without calling the rival a truth.

Per seed it writes
  <DATA>/m32_ast/ast<seed>_{f435w,f555w}.fits      frame, input for rl_rival.py
  <DATA>/m32_fullj_sc_ast<seed>_{f435w,f555w}/     tiles, input for our solver
  <DATA>/m32_ast/ast<seed>_stars.npz               the truth: x, y, v, b, fluxes

CHOICES
 - One star per 40 px cell with +-8 px jitter: test stars never touch each other,
   but land on real stars at random, which is the crowding being tested. Sources
   within 6 px of a 128 px tile border are dropped: cmd_forced ignores that strip.
 - PSF: the measured stamp out to 16 px, tapered to 20, unit flux inside 16. Our
   solver uses a 31x31 crop of it and the rival a 12/16 px cut, so neither is
   handed its own PSF. The real B-V centroid offset (-0.05,+0.12) px is already
   in the two stamps, so both bands use one position.
 - F555W is flat in 21-25 (catalogue magnitudes, VEGA about +4.55), half density
   in 21-22. Colours: real ones (rival catalogue) for V<22; fainter, where real
   colours are cut by the F435W limit, stars.dat minus 0.28 mag.
 - Each star brings its own photon noise: variance 3.75 per count (measured from
   the F435W noise against local level), low-passed in F555W like the frame.
 - The tiles reuse the clean dataset's normalization EXACTLY, so the test stars
   are the only difference from the clean run.

Usage: python ast_make.py 1 2 3 4
"""
import json, shutil, sys
from pathlib import Path
import numpy as np
import torch
from astropy.io import fits
from red_pnp_deconvolve import TorchNorm
from rl_rival import D, FILES, rd
OUT = D/"m32_ast"; BANDS = ("f435w", "f555w"); NVAR = 3.75; N = 2048; VCUT = .26
R = Path("/home/alex/noir_ml/results/cmd_fullframe")
def stamp(band):
    p = rd(FILES[band][2]); y, x = np.indices(p.shape); cy, cx = np.unravel_index(p.argmax(), p.shape); r = np.hypot(y-cy, x-cx)
    t = np.where(r <= 16, 1, np.where(r < 20, .5*(1+np.cos(np.pi*(r-16)/4)), 0)); return p*t/p[r <= 16].sum(), cy, cx
def render(band, x, y, f):
    """Sum of PSFs at sub-pixel positions (Fourier shift of the stamp)."""
    p, cy, cx = stamp(band); im = np.zeros((N+128, N+128)); F = np.fft.fft2(p); u, v = np.fft.fftfreq(p.shape[0])[:, None], np.fft.fftfreq(p.shape[1])[None]
    for a, b, g in zip(x, y, f):
        i, j = int(round(b)), int(round(a)); q = np.fft.ifft2(F*np.exp(-2j*np.pi*(u*(b-i)+v*(a-j)))).real
        im[64+i-cy:64+i-cy+q.shape[0], 64+j-cx:64+j-cx+q.shape[1]] += g*q
    return im[64:-64, 64:-64]
def colours(v, rng):
    c = np.load(R/"analysis/cmd_out_ff_joint_sc/cmd_catalogues.npz"); d = np.loadtxt(D/"m32_sim/stars.dat", skiprows=1); out = np.empty(len(v))
    pools = ((c["rival_m555"], c["rival_colour"]), (d[:, 3]-4.55, d[:, 2]-d[:, 3]-.28))
    for i, m in enumerate(v):
        pv, pc = pools[int(m >= 22)]; w = np.flatnonzero(abs(pv-m) < .1); out[i] = pc[rng.choice(w)]
    return np.clip(out, -.6, 1.6)
def make(seed):
    rng = np.random.default_rng(1000+seed); g = np.arange(24, N-24, 40)+0.; gy, gx = np.meshgrid(g, g, indexing="ij")
    y, x = [(a+rng.uniform(-8, 8, a.shape)).ravel() for a in (gy, gx)]
    ok = np.all([(a % 128 >= 6) & (a % 128 <= 121) for a in (x, y)], 0); x, y = x[ok], y[ok]
    v = np.where(rng.random(len(x)) < 1/7, rng.uniform(21, 22, len(x)), rng.uniform(22, 25, len(x))); b = v+colours(v, rng); mags = dict(f435w=b, f555w=v); flux = {}
    for band in BANDS:
        src = D/f"m32_fullj_sc_{band}"; m = json.loads((src/"meta.json").read_text()); P, n = m["photometry"], m["normalization"]
        flux[band] = P["exptime"]*10**(-.4*(mags[band]-P["stmag_zp"])); s = render(band, x, y, flux[band])
        z = rng.standard_normal(s.shape)*np.sqrt(NVAR*np.maximum(s, 0))
        if band == "f555w": z = np.fft.ifft2(np.fft.fft2(z)*(np.hypot(np.fft.fftfreq(N)[:, None], np.fft.fftfreq(N)[None]) < VCUT)).real
        obs = rd(FILES[band][0]); T = TorchNorm(json.loads((src/"norm.json").read_text())["observed"])
        enc = lambda im: T.forward(torch.from_numpy(np.stack([n["scale_a"]*(im[i:i+128, j:j+128]-n["observed_clipped_median"])+n["target_median"] for i, j in m["corners"]])[:, None])).numpy().astype(np.float32)
        clean = np.load(src/"val_observed.npy")
        if not np.array_equal(enc(obs), clean): raise SystemExit(f"{band}: cannot reproduce the clean dataset byte for byte; refusing")
        OUT.mkdir(exist_ok=True); fits.writeto(OUT/f"ast{seed}_{band}.fits", (obs+s+z).astype(np.float32), overwrite=True)
        dst = D/f"m32_fullj_sc_ast{seed}_{band}"; dst.mkdir(exist_ok=True); e = enc(obs+s+z)
        np.save(dst/"val_observed.npy", e); np.save(dst/"train_observed.npy", e[:1])
        for f in ("val_ideal.npy", "train_ideal.npy", "norm.json"): shutil.copy(src/f, dst/f)
        m["artificial_stars"] = f"ast{seed}: {len(x)} stars added by ast_make.py; val_ideal is the rival on the CLEAN frame"; (dst/"meta.json").write_text(json.dumps(m, indent=2))
        print(f"ast{seed} {band}: {len(x)} stars, added light {s.sum()/(obs-np.percentile(obs, 1)).sum():.3%} of the frame's, faintest/brightest {flux[band].min():.0f}/{flux[band].max():.0f} counts", flush=True)
    np.savez(OUT/f"ast{seed}_stars.npz", x=x, y=y, v=v, b=b, fv=flux["f555w"], fb=flux["f435w"])
if __name__ == "__main__":
    for s in sys.argv[1:]: make(int(s))
