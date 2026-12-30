"""
rl_rival.py

Lucy-Richardson, to reproduce the rival's l160 (F435W) and l640 (F555W).

Needed for artificial-star tests: the rival can only be scored on injected
stars if we can run the rival's method ourselves.

`probe` tries PSF versions and starting guesses on a 768^2 crop, scoring the
inner 512^2 against the rival at several iteration counts. If we have the right
recipe, agreement should be close AND should peak at the header's own count
(160 / 640), which nothing here is tuned to.

RECIPE found 2026-12-22 (rl_out/refine*.txt): the empirical PSF m32?_psf_v2
cut at a radius of 12 px (F435W) / 16 px (F555W), F435W re-centred by
(-0.100, +0.075) px, flat start, whole frame with its sky, at the header's own
iteration counts. The radii and centring were chosen by matching the rival on
the central 512^2, so agreement OUTSIDE that crop is the honest test.

`run` deconvolves a full frame (any FITS on the same grid, so injected frames
too) and saves it in the observed frame's units.
`check` compares the full-frame results with the rival as star catalogues.

Usage: python rl_rival.py probe f435w | probe f555w
       python rl_rival.py run f435w [input.fits] [output.npy]
       python rl_rival.py check
"""
import os, sys, time
from pathlib import Path
import numpy as np
import scipy.fft as sf
from astropy.io import fits
from scipy.ndimage import maximum_filter
D = Path("/home/alex/noir_ml/global/ml-decon/data"); GAIN = {"f435w": 17.81, "f555w": 17.737}
FILES = {"f435w": (D/"m32_l160/m32b_phase_v2ef.fits", D/"m32/m32b_phase_v2l160.fits", D/"m32/m32b_psf_v2.fits", "psf_m32_v2_centred.fits", 160),
         "f555w": (D/"m32_l640/m32v_phase_v2ef.fits", D/"m32_l640/m32v_phase_v2l640.fits", D/"m32_l640/m32v_psf_v2.fits", "psf_m32v_v2_centred.fits", 640)}
W = int(os.environ.get("RL_WORKERS", 4))
rd = lambda f: np.nan_to_num(fits.getdata(f).astype(np.float64)).squeeze()

def otf(p, shape):
    p = p/p.sum(); k = np.zeros(shape); h, w = p.shape; cy, cx = np.unravel_index(p.argmax(), p.shape); k[:h, :w] = p
    return sf.rfft2(np.roll(k, (-cy, -cx), (0, 1)), workers=W)

def rl(b, p, stops, start="flat"):
    """Yield (n, x) at each iteration count in `stops`. Flux-conserving, periodic."""
    K = otf(p, b.shape); b = np.maximum(b, 0); x = np.full_like(b, b.mean()) if start == "flat" else np.maximum(b, 1e-3*b.mean())
    conv = lambda a, k: sf.irfft2(sf.rfft2(a, workers=W)*k, b.shape, workers=W)
    for n in range(1, max(stops)+1):
        m = conv(x, K); x = np.maximum(x*conv(b/np.maximum(m, 1e-6*b.mean()), K.conj()), 0)
        if n in stops: yield n, x

RECIPE = {"f435w": (12, (-.100, .075)), "f555w": (16, (0., 0.))}

def recipe_psf(band):
    R, d = RECIPE[band]; p = rd(FILES[band][2]); y, x = np.indices(p.shape); cy, cx = np.unravel_index(p.argmax(), p.shape)
    u, v = np.fft.fftfreq(p.shape[0])[:, None], np.fft.fftfreq(p.shape[1])[None]
    return np.where(np.hypot(y-cy, x-cx) <= R, np.fft.ifft2(np.fft.fft2(p)*np.exp(2j*np.pi*(u*d[0]+v*d[1]))).real, 0)

def run(band, src=None, dst=None):
    b = rd(src or FILES[band][0]); t = time.time(); N = FILES[band][4]
    # reflect-pad so the periodic FFT does not wrap one edge of the sky onto the other
    P = 32; _, x = next(rl(np.pad(b, P, mode="reflect"), recipe_psf(band), [N]))
    dst = Path(dst or f"rl_out/rl_{band}.npy"); np.save(dst, x[P:-P, P:-P].astype(np.float32)); print(f"{band}: {N} iterations in {time.time()-t:.0f}s -> {dst}")

def check():
    import json
    from argparse import Namespace
    from scipy.spatial import cKDTree
    import cmd_forced as cf
    out = Path("rl_out/cmd_rl")
    for b in ("f435w", "f555w"):
        m = json.loads((D/f"m32_fullj_sc_{b}/meta.json").read_text()); x = np.load(f"rl_out/rl_{b}.npy").astype(float); r = rd(FILES[b][1])*m["observed_to_reference"]["gain"]
        (out/b).mkdir(parents=True, exist_ok=True); np.save(out/b/"val_recon.npy", m["normalization"]["scale_a"]*np.stack([x[i:i+128, j:j+128] for i, j in m["corners"]])[:, None])
        q = np.ones(x.shape, bool); q[640:1408, 640:1408] = False; q[:32] = q[-32:] = False; q[:, :32] = q[:, -32:] = False
        print(f"{b}: pixel residual outside the tuning crop {np.linalg.norm((x-r)[q])/np.linalg.norm(r[q]):.4f}  correlation {np.corrcoef(x[q], r[q])[0,1]:.4f}  flux ratio {x.sum()/r.sum():.4f}")
    _, cat, _ = cf.build(Namespace(run_dir=out, data_prefix="m32_fullj_sc", nsigma=4., edge=4, with_observed=False)); o, r = cat["ours"], cat["rival"]
    P = json.loads((D/"m32_fullj_sc_f555w/meta.json").read_text())["photometry"]; xy = lambda c: np.c_[c["x"], c["y"]]
    v = lambda c: -2.5*np.log10(np.clip(c["cv"], 1e-9, None)/P["exptime"])+P["stmag_zp"]
    T, U = cKDTree(xy(o)), cKDTree(xy(r)); d, j = T.query(xy(r)); e, _ = U.query(xy(o)); vo, vr = v(o), v(r); med = lambda a: (np.median(a), 1.4826*np.median(abs(a-np.median(a))))
    print(f"stack detections: ours-RL {len(o)}, rival {len(r)}; both-band dchi2>=100: {((o['db']>=100)&(o['dv']>=100)).sum()}, {((r['db']>=100)&(r['dv']>=100)).sum()}")
    print("F555W       rival n  found by our RL (chance)   our-RL n  found in rival   dV            d(B-V)")
    for lo in np.arange(20, 24.5, .5):
        s, t = (vr >= lo) & (vr < lo+.5), (vo >= lo) & (vo < lo+.5); h = s & (d <= 1.0001); ch = np.mean([(T.query(xy(r[s])+np.array(k))[0] <= 1.0001).mean() for k in ((7, 5), (-6, 8), (9, -7))])
        g = h & (r["cb"] > 0); g[g] = o["cb"][j[g]] > 0; a = vo[j[h]]-vr[h]; c = -2.5*np.log10(o["cb"][j[g]]/r["cb"][g])-(vo[j[g]]-vr[g])
        print(f"{lo:.1f}-{lo+.5:.1f} {s.sum():8d}   {(d[s]<=1.0001).mean():.3f} ({ch:.2f})          {t.sum():8d}   {(e[t]<=1.0001).mean():.3f}         {med(a)[0]:+.3f}+-{med(a)[1]:.3f}  {med(c)[0]:+.3f}+-{med(c)[1]:.3f}")

def psfs(raw, cen):
    r = rd(raw); y, x = np.indices(r.shape); cy, cx = np.unravel_index(r.argmax(), r.shape); R = np.hypot(y-cy, x-cx)
    return {"raw": r, "raw clipped>=0": np.maximum(r, 0), "raw r<=10": np.where(R <= 10, r, 0), "raw r<=16": np.where(R <= 16, r, 0), "centred31": rd(cen)}

def score(x, r):
    """x, r in the same units; returns pixel residual, correlation, sub-pixel shift, sharpness ratio, peak agreement."""
    f = np.fft.rfft2(x-x.mean()); g = np.fft.rfft2(r-r.mean()); c = np.fft.irfft2(f.conj()*g, x.shape); i = np.unravel_index(c.argmax(), c.shape)
    sh = []
    for ax in (0, 1):
        q = [c[tuple((i[a]+(d if a == ax else 0)) % c.shape[a] for a in (0, 1))] for d in (-1, 0, 1)]
        s = i[ax] if i[ax] < c.shape[ax]//2 else i[ax]-c.shape[ax]; sh.append(s + .5*(q[0]-q[2])/(q[0]-2*q[1]+q[2]))
    pk = (r == maximum_filter(r, 5)) & (r > np.percentile(r, 99)); near = maximum_filter(np.where(x == maximum_filter(x, 3), x, 0), 3)[pk]
    return np.linalg.norm(x-r)/np.linalg.norm(r), np.corrcoef(x.ravel(), r.ravel())[0, 1], sh, x.std()/r.std(), np.median(near/r[pk]), 1.4826*np.median(abs(near/r[pk]-np.median(near/r[pk])))

if __name__ == "__main__":
    if sys.argv[1] == "run": run(*sys.argv[2:]); sys.exit()
    if sys.argv[1] == "check": check(); sys.exit()
    band = sys.argv[2]; obs, riv, raw, cen, N = FILES[band]; c = slice(640, 1408); b, r = rd(obs)[c, c], rd(riv)[c, c]*GAIN[band]; I = slice(128, 640)
    stops = [N//4, N//2, 3*N//4, N, 5*N//4, 3*N//2]
    if len(sys.argv) > 3: stops = [int(v) for v in sys.argv[3].split(",")]
    print(f"{band}: rival {riv.name}, claimed {N} iterations\nPSF, start             iters  resid  corr    shift(y,x)      std ratio  peak ratio +- scatter")
    for name, p in psfs(raw, cen).items():
        for start in (("flat", "data") if name == "raw" else ("flat",)):
            t = time.time()
            for n, x in rl(b, p, stops, start):
                s = score(x[I, I], r[I, I]); print(f"{name+', '+start:22s} {n:5d}  {s[0]:.4f} {s[1]:.4f}  {s[2][0]:+.3f},{s[2][1]:+.3f}   {s[3]:.3f}      {s[4]:.3f} +- {s[5]:.3f}")
            print(f"   ({time.time()-t:.0f}s)", flush=True)
