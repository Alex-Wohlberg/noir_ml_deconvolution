"""
pilot_make.py - one artificial-star frame that asks three questions the ordinary test frames cannot:

 1. Are faint colours guessed? Stars with much more or less F435W light than normal for their F555W magnitude.
 2. Does the second filter invent stars? Stars that exist in ONE filter only.
 3. Why do a few bright stars lose light? Stars of F555W 18-19.5 at chosen positions between pixel centres.

It is saved as test frame 91 (m32_ast/ast91_*, m32_fullj_sc_ast91_*), so the existing Vista job runs it unchanged.
Rendering, noise and tile encoding are ast_make.py's own.

DESIGN (one star per 40 px cell, jittered, as in ast_make.py)
 faint, ~89% of cells: a reference magnitude V0 flat in 22.5-24 and the typical colour c(V0) from stars.dat, then
   (kb, kv) = F435W and F555W light as a multiple of that typical star's: (1,1) (0,1) (.4,1) (2,1) (1,0) (1,.4) (1,2)
 bright, ~11%: F555W flat in 18-19.5, real colours (rival's catalogue), sub-pixel offset of y and x each 0 or .5
   (20% was tried first: it added 20% to the F555W light of the frame, too much)

Usage (from mycode/): PYTHONPATH=. python overnight/pilot/pilot_make.py
"""
import json, shutil
from pathlib import Path
import numpy as np, torch
from astropy.io import fits
import ast_make as M
from red_pnp_deconvolve import TorchNorm
from rl_rival import D, FILES, rd
SEED = 91; N = 2048; KS = ((1, 1), (0, 1), (.4, 1), (2, 1), (1, 0), (1, .4), (1, 2))
_d = np.loadtxt(D/"m32_sim/stars.dat", skiprows=1); _v, _c = _d[:, 3]-4.55, _d[:, 2]-_d[:, 3]-.28
_g = np.arange(22, 25.01, .25); _m = [np.median(_c[abs(_v-x) < .15]) for x in _g]
ctyp = lambda v: np.interp(v, _g, _m)
def design(rng):
    g = np.arange(24, N-24, 40)+0.; gy, gx = np.meshgrid(g, g, indexing="ij"); y, x = [(a+rng.uniform(-8, 8, a.shape)).ravel() for a in (gy, gx)]
    ok = np.all([(a % 128 >= 6) & (a % 128 <= 121) for a in (x, y)], 0); y, x = y[ok], x[ok]; n = len(x)
    kind = np.where(rng.random(n) < .11, 7, rng.permutation(np.arange(n) % 7)); br = kind == 7
    for a in (y, x): a[br] = np.floor(a[br])+rng.choice([0, .5], br.sum())
    v0 = np.where(br, rng.uniform(18, 19.5, n), rng.uniform(22.5, 24, n)); col = ctyp(v0)
    r = np.load(M.R/"analysis/cmd_out_ff_joint_sc/cmd_catalogues.npz"); rv, rc = r["rival_m555"], r["rival_colour"]
    for i in np.flatnonzero(br): w = np.argsort(abs(rv-v0[i]))[:25]; col[i] = np.clip(rc[rng.choice(w)], -.6, 1.6)
    k = np.array(KS+((1, 1),))[kind]; return dict(x=x, y=y, kind=kind, v=v0, b=v0+col, kb=k[:, 0], kv=k[:, 1])
if __name__ == "__main__":
    dst = [D/f"m32_fullj_sc_ast{SEED}_{b}" for b in M.BANDS]+[M.OUT/f"ast{SEED}_stars.npz"]
    if any(p.exists() for p in dst): raise SystemExit("frame 91 exists already; refusing to overwrite")
    rng = np.random.default_rng(1000+SEED); t = design(rng); new = {}
    for band, m0, k in (("f435w", t["b"], t["kb"]), ("f555w", t["v"], t["kv"])):
        src = D/f"m32_fullj_sc_{band}"; m = json.loads((src/"meta.json").read_text()); P, n = m["photometry"], m["normalization"]
        typ = P["exptime"]*10**(-.4*(m0-P["stmag_zp"])); f = k*typ; on = f > 0; s = M.render(band, t["x"][on], t["y"][on], f[on])
        z = rng.standard_normal(s.shape)*np.sqrt(M.NVAR*np.maximum(s, 0))
        if band == "f555w": z = np.fft.ifft2(np.fft.fft2(z)*(np.hypot(np.fft.fftfreq(N)[:, None], np.fft.fftfreq(N)[None]) < M.VCUT)).real
        obs = rd(FILES[band][0]); T = TorchNorm(json.loads((src/"norm.json").read_text())["observed"])
        enc = lambda im: T.forward(torch.from_numpy(np.stack([n["scale_a"]*(im[i:i+128, j:j+128]-n["observed_clipped_median"])+n["target_median"] for i, j in m["corners"]])[:, None])).numpy().astype(np.float32)
        if not np.array_equal(enc(obs), np.load(src/"val_observed.npy")): raise SystemExit(f"{band}: cannot reproduce the clean dataset; refusing")
        e = enc(obs+s+z); w = D/f"m32_fullj_sc_ast{SEED}_{band}"; w.mkdir(); np.save(w/"val_observed.npy", e); np.save(w/"train_observed.npy", e[:1])
        for q in ("val_ideal.npy", "train_ideal.npy", "norm.json"): shutil.copy(src/q, w/q)
        m["artificial_stars"] = f"ast{SEED}: {len(f)} pilot stars (overnight/pilot/pilot_make.py); val_ideal is the rival on the CLEAN frame"; (w/"meta.json").write_text(json.dumps(m, indent=2))
        fits.writeto(M.OUT/f"ast{SEED}_{band}.fits", (obs+s+z).astype(np.float32)); new[f"f{band[1]}"] = f; new[f"typ{band[1]}"] = typ
        print(f"{band}: added light {s.sum()/(obs-np.percentile(obs, 1)).sum():.2%} of the frame's; largest encoded value {e.max():.3f} (clean {np.load(src/'val_observed.npy').max():.3f})")
    np.savez(dst[-1], **t, **new); print("stars per kind", np.bincount(t["kind"]), " columns:", list(t)+list(new))
