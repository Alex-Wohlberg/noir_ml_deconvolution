"""
domain_shift_arms.py

How much of the sim -> real drop is caused by two measured mismatches?

  V: the real F555W frame has no power above ~0.3 cyc/px (it was low-pass
     filtered); the sim has white noise there. Arm V1 = sim with that filter.
     The PSF passes < 1e-5 of the power up there, so the filter removes no star
     information: any loss of quality is pure distribution shift.
  B: real F435W stars are ~1.28x brighter than the sim's at the same F555W,
     and the noise is higher. Arm B1 = sim rescaled + topped-up noise.

`make`  writes drop-in val data dirs (first 8 patches) for the production ADMM.
`score` detects truth and reconstruction with ONE absolute flux cut (a shared
        magnitude limit), then reports real/false counts and completeness by
        significance bin.

Usage: python domain_shift_arms.py make | python domain_shift_arms.py score
"""
import csv, json, sys
from pathlib import Path
import numpy as np
import torch
from astropy.io import fits
from scipy.ndimage import maximum_filter, uniform_filter
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree
from red_pnp_deconvolve import TorchNorm

ML = Path("/home/alex/noir_ml/global/ml-decon/data"); OUT = Path("faint_audit_out/arms")
SCALE = 1.28; IDX = np.linspace(0, 1, 8)
TN = lambda d: TorchNorm(d)
def fwd(n, a): return TN(n).forward(torch.from_numpy(a).double()).numpy()
def inv(n, a): return TN(n).inverse(torch.from_numpy(a).double()).numpy()

def lowpass(im):
    k = np.hypot(np.fft.fftfreq(im.shape[0])[:, None], np.fft.rfftfreq(im.shape[1])[None])
    return np.fft.irfft2(np.fft.rfft2(im) * np.exp(-1.9 * (k / .28) ** 10), im.shape)

def make():
    rng = np.random.default_rng(0)
    for band, arms in (("f555w", ("V0", "V1")), ("f435w", ("B0", "B1"))):
        src = ML / f"m32_sim_{band}_p128_common"; norm = json.loads((src / "norm.json").read_text())
        rows = [r for r in csv.DictReader(open(src / "manifest.csv")) if r["split"] == "val"]
        pick = [rows[int(i * (len(rows) - 1))] for i in IDX]
        o = np.nan_to_num(fits.getdata(ML / f"m32_sim/sim_{band}_conv.fits").astype(float))
        t = np.nan_to_num(fits.getdata(ML / f"m32_sim/sim_{band}_truth.fits").astype(float))
        psf = fits.getdata(f"psf_m32sim_{band}.fits").astype(float); psf /= psf.sum()
        # check the manifest corners really index this frame
        ref = np.load(src / "val_observed.npy", mmap_mode="r")[0, 0]
        y, x = int(rows[0]["corner_y"]), int(rows[0]["corner_x"])
        err = abs(fwd(norm["observed"], o[y:y+128, x:x+128].copy()) - ref).max()
        assert err < 1e-3, f"corner convention wrong ({err})"
        for arm in arms:
            oo, tt = o, t
            if arm == "V1": oo = lowpass(o)
            if arm == "B1":
                sky = np.median(o); oo = sky + SCALE * (o - sky); tt = SCALE * t
                oo = oo + rng.normal(0, np.sqrt(37**2 - (27 * SCALE)**2), o.shape)
            m = fftconvolve(tt, psf, mode="same")
            G, S = np.linalg.lstsq(np.c_[m[20:-20, 20:-20].ravel(), np.ones(m[20:-20, 20:-20].size)], oo[20:-20, 20:-20].ravel(), rcond=None)[0]
            d = OUT / arm; d.mkdir(parents=True, exist_ok=True)
            cut = lambda im: np.stack([im[int(r["corner_y"]):int(r["corner_y"])+128, int(r["corner_x"]):int(r["corner_x"])+128] for r in pick])[:, None]
            np.save(d / "val_observed.npy", fwd(norm["observed"], cut(oo)).astype(np.float32))
            np.save(d / "val_ideal.npy", fwd(norm["ideal"], cut(tt)).astype(np.float32))
            (d / "norm.json").write_text(json.dumps(norm))
            (d / "fit.json").write_text(json.dumps(dict(gain=G, sky=S, band=band)))
            print(arm, f"gain {G:.3f} sky {S:.1f}  z max obs {np.load(d/'val_observed.npy').max():.3f}")

def peaks(im, cut):
    s = uniform_filter(im, 3) * 9
    p = (im == maximum_filter(im, 3)) & (s > cut) & (im > 0); p[:6] = p[-6:] = False; p[:, :6] = p[:, -6:] = False
    y, x = np.where(p); return np.c_[y, x], s[y, x]

def score():
    print("arm   cut |  n_true  n_det  real false  compl purity |  completeness by true dchi2: 25-50 50-100 100-250 250-1000 >1000 | flux(all) flux(matched med) chance")
    for arm in sys.argv[2:] or ("V0", "V1", "B0", "B1"):
        d = OUT / arm; f = OUT / f"{arm}_rec/val_recon.npy"
        if not f.exists(): print(arm, "missing"); continue
        norm = json.loads((d / "norm.json").read_text()); band = json.loads((d / "fit.json").read_text())["band"]
        t = inv(norm["ideal"], np.load(d / "val_ideal.npy"))[:, 0]; r = np.load(f).reshape(t.shape).astype(float)
        psf = fits.getdata(f"psf_m32sim_{band}.fits").astype(float); psf /= psf.sum(); q = (psf**2).sum()
        sig = {"V0": 100., "V1": 100., "B0": 46.*1.0, "B1": 67.}[arm]   # total bkg sigma, real-frame values for the B1 arm
        for K in (25, 100):
            cut = np.sqrt(K / q) * sig; T = D = R = 0; B = np.zeros((5, 2)); fr = []; ch = 0
            for a, b in zip(t, r):
                pt, ft = peaks(a, cut); pd, fd = peaks(b - np.median(b), cut); T += len(pt); D += len(pd)
                if not len(pd): continue
                dist, j = cKDTree(pd).query(pt); order = np.argsort(-ft); used = set(); hit = np.zeros(len(pt), bool)
                for i in order:
                    if dist[i] <= 1.0001 and j[i] not in used: used.add(j[i]); hit[i] = True; fr.append(fd[j[i]] / ft[i])
                R += hit.sum(); ch += (cKDTree(pd).query((pt + [11, 7]) % 128)[0] <= 1.0001).sum()
                sn = ft**2 * q / sig**2
                for n, (lo, hi) in enumerate(((25, 50), (50, 100), (100, 250), (250, 1000), (1000, 1e12))):
                    m = (sn >= lo) & (sn < hi); B[n] += hit[m].sum(), m.sum()
            c = " ".join(f"{h/n:.2f}({int(n)})" if n else "  -  " for h, n in B)
            print(f"{arm}  {K:4d} | {T:6d} {D:6d} {R:6d} {D-R:5d}  {R/T:.3f} {R/max(D,1):.3f} | {c} | {r.sum()/t.sum():.3f}  {np.median(fr):.3f}  {ch/T:.2f}")
if __name__ == "__main__": {"make": make, "score": score}[sys.argv[1]]()
