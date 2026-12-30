"""
sim_make.py

The whole simulated frame cut into the same 128 px tiles as the real frame, so
our solver and the rival's method can be scored on a sky where every star is
known (stars.dat). Writes <DATA>/m32_simfull_{f435w,f555w}/ for the solver and
runs the rival's method with the simulation's own PSF (rl_out/sim_<band>.npy).

The values are checked against the training set's own held-out patches.

Usage: python sim_make.py tiles | rival f435w | rival f555w
"""
import csv, json, shutil, sys, time
import numpy as np, torch
from scipy.signal import fftconvolve
from red_pnp_deconvolve import TorchNorm
from rl_rival import D, FILES, rd, rl
S = D/"m32_sim"
if sys.argv[1] == "tiles":
    C = [(i, j) for i in range(0, 2048, 128) for j in range(0, 2048, 128)]
    for b in ("f435w", "f555w"):
        src, dst = D/f"m32_sim_{b}_p128_common", D/f"m32_simfull_{b}"; dst.mkdir(exist_ok=True); n = json.loads((src/"norm.json").read_text()); o, t = rd(S/f"sim_{b}_conv.fits"), rd(S/f"sim_{b}_truth.fits")
        for name, im, k in (("observed", o, "observed"), ("ideal", t, "ideal")):
            z = TorchNorm(n[k]).forward(torch.from_numpy(np.stack([im[i:i+128, j:j+128] for i, j in C])[:, None])).numpy().astype(np.float32); np.save(dst/f"val_{name}.npy", z); np.save(dst/f"train_{name}.npy", z[:1])
            ref = np.load(src/f"val_{name}.npy", mmap_mode="r"); rows = [r for r in csv.DictReader(open(src/"manifest.csv")) if r["split"] == "val"]; same = [(q, C.index((int(r["corner_y"]), int(r["corner_x"])))) for q, r in enumerate(rows) if (int(r["corner_y"]), int(r["corner_x"])) in C]
            print(b, name, "max difference from the training set's own patches", max(float(abs(ref[q].squeeze()-z[c, 0]).max()) for q, c in same), f"({len(same)} shared tiles)")
        shutil.copy(src/"norm.json", dst/"norm.json"); p = rd(f"psf_m32sim_{b}.fits"); m = fftconvolve(t, p/p.sum(), mode="same")[200:-200, 200:-200].ravel(); g = np.linalg.lstsq(np.c_[m, np.ones_like(m)], o[200:-200, 200:-200].ravel(), rcond=None)[0]
        (dst/"meta.json").write_text(json.dumps(dict(corners=C, gain=g[0], sky=g[1], normalization=dict(scale_a=1.0), source="m32_sim, all 256 tiles; held-out blocks (0,2) and (2,3)"), indent=1)); print(b, "gain, sky", g)
else:
    b = sys.argv[2]; o = rd(S/f"sim_{b}_conv.fits"); t = time.time(); _, x = next(rl(np.pad(o, 32, mode="reflect"), rd(f"psf_m32sim_{b}.fits"), [FILES[b][4]])); np.save(f"rl_out/sim_{b}.npy", x[32:-32, 32:-32].astype(np.float32)); print(b, FILES[b][4], "iterations", round(time.time()-t), "s")
