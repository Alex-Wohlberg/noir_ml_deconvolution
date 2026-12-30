"""plant.py [test]: frames 131-134 = clean real frame + planted stars. Star numbers, places, brightness mix and star noise as frames 111-118 (planted_make.Rng, ast_make); new seeds (1000+s).
Colours: a random entry of the network's clean-frame list with the same F555W (within 0.1 mag, S/N > 5 in F555W), zero points of frames 1-4 removed.
131, 132 (kind N): ast_make's PSF stamp, as in 111-118.   133, 134 (kind T): the stamp + ALL measured errors: 2-D correction, brightness-dependent trail (interpolated in log S/N, not in Method E's steps) and the
local F435W-F555W offset.   test: my copy of the recipe must reproduce frame 1 to the last bit."""
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.dont_write_bytecode = True; MY = "/home/alex/noir_ml/mycode"; sys.path[:0] = [MY, MY+"/overnight/planted", MY+"/overnight/2026-12-29_night/evidence2"]; os.chdir(MY)
import numpy as np, json; from pathlib import Path; import ast_make as A, planted_make as P, evidence as V; from rl_rival import D, FILES, rd; from astropy.io import fits
OUT = Path(MY)/"overnight/2026-12-29_night/confirm/frames"; N = A.N; KIND = {131: "N", 132: "N", 133: "T", 134: "T"}; MID = np.array([22, 28, 37, 48, 64, 89, 126, 182, 265, 400.])
B = np.load(MY+"/overnight/2026-12-29_night/critic/base.npz"); ZV, ZB = -.060, -.038; ok = (B["sv0"] > 5) & (B["sb0"] > 0); LV, LC = B["v0"][ok]-ZV, (B["b0"]-ZB-B["v0"]+ZV)[ok]
def colours(v, rng):
    """the bright end is thin: the 15 nearest in F555W where fewer than 15 lie within 0.1 mag"""
    d = [abs(LV-m) for m in v]; return np.clip([LC[rng.choice(np.flatnonzero(q < .1) if (q < .1).sum() >= 15 else np.argsort(q)[:15])] for q in d], -.6, 1.6)
PS, REG = V.psfs("psf2d_trail.npz"), V.regmap("registration.npz")
def render(band, x, y, f, sn=None):
    """ast_make.render; with sn (F555W S/N of each star) the measured PSF errors are added"""
    p, cy, cx = A.stamp(band); b = A.BANDS.index(band); im = np.zeros((N+128, N+128)); u, v = np.fft.fftfreq(p.shape[0])[:, None], np.fft.fftfreq(p.shape[1])[None]; F = np.fft.fft2(p); r = 15
    if sn is not None:
        t = np.interp(np.log2(sn), np.log2(MID), np.arange(10)); FC = []
        for c in range(10): q = np.zeros(p.shape); q[cy-r:cy+r+1, cx-r:cx+r+1] = (PS[c, b]-V.PSF[b])[31-r:32+r, 31-r:32+r]; FC.append(np.fft.fft2(q))
    for n, (a, d, g) in enumerate(zip(x, y, f)):
        i, j = int(round(d)), int(round(a)); G = F; ox = oy = 0.
        if sn is not None:
            k = min(int(t[n]), 8); w = t[n]-k; G = F+(1-w)*FC[k]+w*FC[k+1]
            if b == 0: ox, oy = REG[:, min(127, int(d+.5)//16), min(127, int(a+.5)//16)]
        q = np.fft.ifft2(G*np.exp(-2j*np.pi*(u*(d-i+oy)+v*(a-j+ox)))).real; im[64+i-cy:64+i-cy+q.shape[0], 64+j-cx:64+j-cx+q.shape[1]] += g*q
    return im[64:-64, 64:-64]
def make(s, rng, col, kind):
    g = np.arange(24, N-24, 40)+0.; gy, gx = np.meshgrid(g, g, indexing="ij"); y, x = [(a+rng.uniform(-8, 8, a.shape)).ravel() for a in (gy, gx)]; k = np.all([(a % 128 >= 6) & (a % 128 <= 121) for a in (x, y)], 0); x, y = x[k], y[k]
    v = np.where(rng.random(len(x)) < 1/7, rng.uniform(21, 22, len(x)), rng.uniform(22, 25, len(x))); b = v+col(v, rng); mags = dict(f435w=b, f555w=v); o, fl = {}, {}
    for band in A.BANDS:
        Q = json.loads((D/f"m32_fullj_sc_{band}/meta.json").read_text())["photometry"]; fl[band] = Q["exptime"]*10**(-.4*(mags[band]-Q["stmag_zp"]))
        if band == "f435w": q5 = json.loads((D/"m32_fullj_sc_f555w/meta.json").read_text())["photometry"]; sn = q5["exptime"]*10**(-.4*(v-q5["stmag_zp"]))*.9224/881
        z0 = render(band, x, y, fl[band], sn if kind == "T" else None); z = rng.standard_normal(z0.shape)*np.sqrt(A.NVAR*np.maximum(z0, 0))
        if band == "f555w": z = np.fft.ifft2(np.fft.fft2(z)*(np.hypot(np.fft.fftfreq(N)[:, None], np.fft.fftfreq(N)[None]) < A.VCUT)).real
        o[band] = (rd(FILES[band][0])+z0+z).astype(np.float32)
    return o, dict(x=x, y=y, v=v, b=b, fv=fl["f555w"], fb=fl["f435w"])
if __name__ == "__main__":
    if sys.argv[1:] == ["test"]:
        o, t = make(1, np.random.default_rng(1001), A.colours, "N"); print("frame 1 reproduced to the bit:", all(np.array_equal(o[b], fits.getdata(D/f"m32_ast/ast1_{b}.fits")) for b in A.BANDS), all(np.array_equal(t[k], np.load(D/"m32_ast/ast1_stars.npz")[k]) for k in t)); sys.exit()
    for s, kind in KIND.items():
        if (OUT/f"ast{s}_stars.npz").exists(): print(s, "exists"); continue
        r = P.Rng(np.random.default_rng(1000+s)); o, t = make(s, r, colours, kind); assert r.n == 1; [fits.writeto(OUT/f"ast{s}_{b}.fits", o[b], overwrite=True) for b in A.BANDS]; np.savez(OUT/f"ast{s}_stars.npz", kind=kind, **t)
        v, c = t["v"], t["b"]-t["v"]; print(s, kind, len(v), "stars; 19-21", (v < 21).sum(), "21-22", ((v >= 21) & (v < 22)).sum(), "22.5-24", ((v >= 22.5) & (v < 24)).sum(), "| median colour (scatter) at 21, 22, 23, 24:", [f"{np.median(q):+.2f} ({1.48*np.median(abs(q-np.median(q))):.2f})" for l in (21, 22, 23, 23.9) for q in [c[abs(v-l-.3) < .3]]], flush=True)
