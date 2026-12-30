"""
snr_floor.py

Which band limits the CMD's depth, and do our faint extras behave like stars?

Truth-free tests on the real frame using the saved stack catalogues:
 1. which band's dchi2 >= 100 requirement rejects the faint stack detections;
 2. for sources only WE find, versus sources both find, the forward check: does
    the OBSERVED frame, with every OTHER reconstructed source subtracted, show
    PSF-shaped flux at that pixel? A real star gives fitted/claimed flux ~ 1.
    A control at random nearby pixels gives the zero level.
The reconstruction was fitted to this same frame, so (2) can expose fabrication
but cannot prove reality; only injection does that.

Usage: python snr_floor.py joint_t188 m32_fullj cmd_bands_full_joint
"""
import json, sys
import numpy as np
from argparse import Namespace
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.signal import fftconvolve
import cmd_forced as cf
from cmd_two_band import PSF
from red_pnp_deconvolve import load_kernel
arm, prefix, run = sys.argv[1:4]
z = np.load(f"faint_audit_out/{arm}_stack.npz"); o, r = z["ours"], z["rival"]
B = {b: cf.load_band(b, Path("/home/alex/noir_ml/results/cmd_fullframe")/run, prefix) for b in cf.BANDS}
p = B["f555w"]["meta"]["photometry"]
mag = lambda c: -2.5*np.log10(np.clip(c["cv"], 1e-9, None)/p["exptime"]) + p["stmag_zp"]
mo = mag(o) + .111
print("ours, which cut rejects (stack detections with V dchi2>=100):")
for lo in np.arange(21, 24, .5):
    s = (mo >= lo) & (mo < lo+.5) & (o["dv"] >= 100); print(f"  V {lo:.1f}: n {s.sum():6d}  also pass B {np.mean(o['db'][s]>=100):.2f}")
keep = (o["db"] >= 100) & (o["dv"] >= 100); O = o[keep]; M = mo[keep]
rr = r[(r["db"] >= 25) & (r["dv"] >= 25)]
both = cKDTree(np.c_[rr["x"], rr["y"]]).query(np.c_[O["x"], O["y"]])[0] <= 1.5
print("forward check, fitted/claimed flux in the residual-plus-source image:")
for b in cf.BANDS:
    psf = np.asarray(load_kernel(PSF[b]), float); psf /= psf.sum(); n2 = (psf**2).sum(); fl = psf[::-1, ::-1]
    A, C = {}, {}
    for k, (y0, x0) in enumerate(B[b]["corners"]):
        rec, obs = B[b]["cubes"]["ours"][k].astype(float), B[b]["cubes"]["observed"][k]
        res = obs - fftconvolve(rec, psf, mode="same"); res -= np.median(res[16:-16, 16:-16])
        A[(y0, x0)] = fftconvolve(res, fl, mode="same")/n2
    key = "cb" if b == "f435w" else "cv"; sa = B[b]["scale_a"]
    y, x = O["y"].astype(int), O["x"].astype(int); yy, xx = y % 128, x % 128
    ok = (yy > 16) & (yy < 112) & (xx > 16) & (xx < 112)
    add = np.array([A[(a//128*128, c//128*128)][a % 128, c % 128] for a, c in zip(y, x)])
    claim = O[key]*sa
    for lab, g in (("both", both), ("only ours", ~both)):
        print(f"  {b} {lab:9s}", " ".join(f"V{lo:.1f}: {np.median(1+add[s]/claim[s]):.2f} (n{s.sum()})" for lo in (21., 21.5, 22., 22.5) for s in [ok & g & (M >= lo) & (M < lo+.5)] if s.sum() > 20))
