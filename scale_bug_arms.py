"""
scale_bug_arms.py

Does the brightness scaling in make_band_patches.py hurt the JOINT prior?

make_band_patches sets  scale_a = beta / std(real).  For a single-band prior
beta IS that band's sim background std, so this matches real to sim. The joint
prior's beta (68.29) is the geometric mean of the two bands' stds (46.3, 99.4),
so its real F435W frame is over-scaled by 68.29/46.33 = 1.474 and its real
F555W frame under-scaled by 68.29/99.38 = 0.687 relative to training.

SIM arms (truth known), 8 val patches each:
  B0/V0  sim as trained       B2/V2  sim pushed through the same wrong scaling
REAL arms (compared with the rival, which is NOT a truth), 8 patches each:
  RB0/RV0  scale_a as used    RB1/RV1  scale_a = std(sim)/std(real)

`make` writes the data dirs; `score` divides every reconstruction by its scale
and uses one absolute flux cut per band, so all arms share a magnitude limit.

Usage: python scale_bug_arms.py make | python scale_bug_arms.py score
"""
import json, sys
from pathlib import Path
import numpy as np
from astropy.io import fits
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree
from domain_shift_arms import ML, fwd, inv, peaks
OUT = Path("faint_audit_out/scale_arms"); BETA = 68.287974; STD = {"f435w": 46.33, "f555w": 99.38}
PSF_R = {"f435w": "psf_m32_v2_centred.fits", "f555w": "psf_m32v_v2_centred.fits"}

def unit(f): p = fits.getdata(f).astype(float); return p / p.sum()

def make():
    for band, L in (("f435w", "B"), ("f555w", "V")):
        n = json.loads((ML/f"m32_sim_{band}_p128_common/norm.json").read_text()); med = n["observed"]["median"]
        # simulated arms: reuse the unmodified B0/V0 patches already cut
        src = Path(f"faint_audit_out/arms/{L}0"); fit = json.loads((src/"fit.json").read_text())
        o, t = inv(n["observed"], np.load(src/"val_observed.npy")), inv(n["ideal"], np.load(src/"val_ideal.npy"))
        for k, s in ((0, 1.), (2, BETA/STD[band])):
            d = OUT/f"{L}{k}"; d.mkdir(parents=True, exist_ok=True)
            np.save(d/"val_observed.npy", fwd(n["observed"], med + s*(o-med)).astype(np.float32))
            np.save(d/"val_ideal.npy", fwd(n["ideal"], s*t).astype(np.float32)); (d/"norm.json").write_text(json.dumps(n))
            (d/"arm.json").write_text(json.dumps(dict(band=band, scale=s, gain=fit["gain"], sky=med+s*(fit["sky"]-med), psf=f"psf_m32sim_{band}.fits", real=0)))
        # real arms: same 8 tiles in both bands
        m = json.loads((ML/f"m32_fullj_{band}/meta.json").read_text()); N = m["normalization"]
        im = np.nan_to_num(fits.getdata(m["observed_fits"]).astype(float)); rf = np.nan_to_num(fits.getdata(m["reference_fits"]).astype(float))
        C = [m["corners"][i] for i in np.linspace(0, len(m["corners"])-1, 10).astype(int)[1:-1]]
        cut = lambda a: np.stack([a[y:y+128, x:x+128] for y, x in C])[:, None]
        for k, a in ((0, N["scale_a"]), (1, STD[band]/N["observed_clipped_std"])):
            d = OUT/f"R{L}{k}"; d.mkdir(parents=True, exist_ok=True)
            f = lambda c: a*(c-N["observed_clipped_median"]) + med
            np.save(d/"val_observed.npy", fwd(n["observed"], f(cut(im))).astype(np.float32))
            np.save(d/"val_ideal.npy", (a*m["observed_to_reference"]["gain"]*cut(rf)).astype(np.float32))
            (d/"norm.json").write_text(json.dumps(dict(observed=n["observed"], ideal=dict(method="linear", lo=0., hi=1.))))
            (d/"arm.json").write_text(json.dumps(dict(band=band, scale=a, gain=1., sky=f(N["sky_sparse_raw_counts"]), psf=PSF_R[band], real=1)))
            print(f"R{L}{k} scale {a:.4f} sky {f(N['sky_sparse_raw_counts']):.1f}")

def score():
    print("arm  scale  cut | n_ref n_det match extra compl purity | compl by flux/cut 1-1.5 1.5-2.5 2.5-5 >5 | flux ratio of matches: faint(1-2.5) bright(>5) nMAD | total flux | demand ratio")
    for arm in sys.argv[2:] or ("B0", "B2", "V0", "V2", "RB0", "RB1", "RV0", "RV1"):
        d = OUT/arm; f = OUT/f"{arm}_rec/val_recon.npy"
        if not f.exists(): print(arm, "missing"); continue
        a = json.loads((d/"arm.json").read_text()); n = json.loads((d/"norm.json").read_text()); s = a["scale"]
        t = np.load(d/"val_ideal.npy").astype(float); t = (t if a["real"] else inv(n["ideal"], t))[:, 0]/s
        r = np.load(f).reshape(t.shape).astype(float)/s
        o = (inv(n["observed"], np.load(d/"val_observed.npy"))[:, 0] - a["sky"])/s
        q = (unit(a["psf"])**2).sum()
        for K in (25, 100):
            cut = np.sqrt(K/q)*STD[a["band"]]; T = D = R = 0; B = np.zeros((4, 2)); F = []
            for u, v in zip(t, r):
                pt, ft = peaks(u - np.median(u), cut); pd, fd = peaks(v - np.median(v), cut); T += len(pt); D += len(pd)
                if not len(pd) or not len(pt): continue
                dist, j = cKDTree(pd).query(pt); used = set(); hit = np.zeros(len(pt), bool)
                for i in np.argsort(-ft):
                    if dist[i] <= 1.0001 and j[i] not in used: used.add(j[i]); hit[i] = 1; F.append((ft[i]/cut, fd[j[i]]/ft[i]))
                R += hit.sum()
                for e, (lo, hi) in enumerate(((1, 1.5), (1.5, 2.5), (2.5, 5), (5, 1e9))):
                    g = (ft >= lo*cut) & (ft < hi*cut); B[e] += hit[g].sum(), g.sum()
            F = np.array(F); lo, hi = F[F[:, 0] < 2.5, 1], F[F[:, 0] > 5, 1]
            w = " ".join(f"{h/max(m,1):.2f}({int(m)})" for h, m in B)
            print(f"{arm:4s} {s:.3f} {K:4d} | {T:5d} {D:5d} {R:5d} {D-R:5d} {R/T:.3f} {R/max(D,1):.3f} | {w} | {np.median(lo):.3f} {np.median(hi):.3f} {1.4826*np.median(abs(F[:,1]-np.median(F[:,1]))):.3f} | {r.sum()/t.sum():.3f} | {a['gain']*r.sum()/o.sum():.3f}")
if __name__ == "__main__": {"make": make, "score": score}[sys.argv[1]]()
