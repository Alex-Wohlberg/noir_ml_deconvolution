"""
bench_gpu.py [--iters 145] [--strips 3]

How long does one 32-tile strip take with each speed switch of solve_frame.py, and
does the switch change the stars? F555W, network `cross`, real clean frame. Each
switch solves the strips in one process; the first is reported apart, because it
includes start-up and compilation, and the others give the time per strip.

Stars are compared with the full-precision solve of the SAME seed. They are CHOSEN on
a third solve with another seed: choosing them on the reference favours stars that
came out bright there and makes every other solve look 0.005-0.008 mag too faint,
as much as the limit of the rule (found by the reviewer, 29 December). The row
"another seed" shows how much two equally good solves differ. Rule: fast/RULES.md.

The first line checks, on this machine, that solve_frame.py gives the same numbers as
the solver started the old way.
"""
import argparse, os, re, subprocess, sys, tempfile, shutil
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; MY = H.parent if (H.parent/"solve_frame.py").exists() else H; sys.path.insert(0, str(MY)); ML = Path(os.environ.get("ML_DECON", "/home/alex/noir_ml/global/ml-decon"))
CK = Path(os.environ.get("CK", ML/"m32sim_arms/ckpt_m32xb_cross/best.pt")); C = int(os.environ.get("STRIP", 32))
ROWS = {"full precision": [], "chooses the stars": [], "another seed": [], "cudnn benchmark": ["--cudnn-benchmark"], "channels last": ["--channels-last", "--cudnn-benchmark"], "bf16": ["--amp", "bf16", "--channels-last", "--cudnn-benchmark"], "fp16": ["--amp", "fp16", "--channels-last", "--cudnn-benchmark"], "fp16 compiled": ["--amp", "fp16", "--channels-last", "--cudnn-benchmark", "--compile"]}
SEED = {"chooses the stars": 12, "another seed": 11}; mad = lambda x: 1.4826*np.median(abs(x-np.median(x)))
def solver(iters, seed, t): return ["--prior", "cond", "--split", "val", "--split-norms", "--rho", ".1", "--rho-scale", "1.05", "--denoise-steps", "4", "--t-max", "188", "--t-min", "1", "--lam", ".01", "--renoise", "--iters", iters, "--n-show", "0", "--no-fits", "--log-every", "100", "--seed", seed, "--ckpt", CK, "--psf-file", "psf_m32v_v2_centred.fits", "--cross-data-dir", t/"f435w"]
def call(cmd): return subprocess.run(list(map(str, cmd)), cwd=MY, capture_output=True, text=True)
def main():
    p = argparse.ArgumentParser(); p.add_argument("--iters", type=int, default=145); p.add_argument("--strips", type=int, default=3); p.add_argument("--only", nargs="*"); a = p.parse_args()
    from scipy.ndimage import maximum_filter, uniform_filter
    from starfield import SIGMA_DET
    from solve_frame import strip_sky
    with tempfile.TemporaryDirectory(dir=os.environ.get("SCRATCH")) as t:
        t = Path(t); n = C*a.strips
        for b in ("f435w", "f555w"):
            s, d = ML/f"data/m32_fullj_sc_{b}", t/b; d.mkdir(); [shutil.copy(s/f, d/f) for f in ("norm.json", "meta.json")]
            for c in ("observed", "ideal"): np.save(d/f"val_{c}.npy", np.load(s/f"val_{c}.npy", mmap_mode="r")[64:64+n])
        im = {}; f3 = lambda q: 9*uniform_filter(q, (0, 3, 3))
        for i, (name, sw) in enumerate((k, v) for k, v in ROWS.items() if not a.only or k in a.only or i_need(k)):
            o = t/f"o{i}"; r = call([sys.executable, MY/"solve_frame.py", "--data-dir", t/"f555w", "--out", o, "--chunk", C, *sw, "--", *solver(a.iters, SEED.get(name, 10), t)]); sec = [float(x) for x in re.findall(r"([\d.]+)s$", r.stdout, re.M)]
            if r.returncode or len(sec) != a.strips: print(f"{name:17s} FAILED: {(r.stderr+''.join(f.read_text() for f in o.glob('*.log')))[-400:]}", flush=True); continue
            im[name] = np.concatenate([np.load(o/f"chunk_{s:04d}/val_recon.npy")[:, 0] for s in range(0, n, C)])
            if name == "full precision":
                q = call([sys.executable, MY/"admm_diffusion_deconvolve.py", "--indices", f"0:{C}", "--sky", strip_sky(t/"f555w", 0, C, "meta", "meta", "0"), "--data-dir", t/"f555w", "--out-dir", t/"direct", *solver(a.iters, 10, t)])
                if q.returncode: print("old way FAILED:", q.stderr[-400:])
                else: x = np.load(t/"direct/val_recon.npy")[:, 0]; y = im[name][:C]; print("same numbers as the old way:", bool(np.array_equal(x, y)), f"(largest difference {abs(x-y).max():.3g}, brightest pixel {y.max():.3g})")
            line = f"{name:17s} {np.mean(sec[1:] or sec):7.1f} s per strip  (first {sec[0]:.1f} s)"
            if name in ("full precision", "chooses the stars") or not {"full precision", "chooses the stars"} <= im.keys(): print(line, flush=True); continue
            ch = im["chooses the stars"]; pk = ch >= maximum_filter(ch, (0, 3, 3)); s, f, g = (f3(im[k])[pk] for k in ("chooses the stars", "full precision", name)); k = (s > 5*SIGMA_DET[1]) & (f > 0) & (g > 0); dm = -2.5*np.log10(g[k]/f[k]); q = s[k] > 20*SIGMA_DET[1]
            print(line+f"   S/N > 5: median {np.median(dm):+.4f} +- {1.25*mad(dm)/len(dm)**.5:.4f}, scatter {mad(dm):.3f}   S/N > 20: {np.median(dm[q]):+.4f}, {mad(dm[q]):.3f}   ({len(dm)} stars)", flush=True)
i_need = lambda k: k in ("full precision", "chooses the stars", "another seed")
if __name__ == "__main__": main()
