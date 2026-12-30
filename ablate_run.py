"""Run one graikos_deconvolve config on grid_00002, score it with
photometry_compare, print a single comparable result row.

Lives in the project dir on purpose: these runs take hours and the scratchpad
under /tmp gets cleaned mid-session.

Usage:  python ablate_run.py <label> [graikos_deconvolve args...]
Output: ablate/<label>/  (fits, png, phot/)

Reference rows, all --iters 1500 --l1-thresh 8e-7:
    none        (no prior)      65.3%  8.1%  max 0.507  RMSE 1.09e-4
    red  frac 0.3               60.3%  6.4%  max 0.479  RMSE 1.62e-4
    red  frac 1.0               22.3% 10.0%  DIVERGED (flux 134x)
"""
import re
import subprocess
import sys
import time

PY = sys.executable
CWD = "/home/alex/noir_ml/mycode"
IN = "patches/blurry/fits/grid_00002_original.fits"
TRUTH = "patches/sharp/fits/grid_00002_original.fits"

HEADER = (f"{'config':<28} {'compl':>7} {'spur':>7} {'max/tru':>7} "
          f"{'aper':>7} {'flux':>7} {'poserr':>6} {'RMSE':>10} {'time':>7}")


def grab(pat, txt):
    m = re.search(pat, txt)
    return float(m.group(1)) if m else float("nan")


def main():
    label, extra = sys.argv[1], sys.argv[2:]
    out = f"ablate/{label}"
    t0 = time.time()
    r = subprocess.run([PY, "graikos_deconvolve.py", "--input", IN,
                        "--truth", TRUTH, "--out-dir", out] + extra,
                       cwd=CWD, capture_output=True, text=True)
    if r.returncode:
        print(f"{label:<28} FAILED rc={r.returncode}\n"
              f"{r.stdout[-2000:]}\n{r.stderr[-2000:]}", flush=True)
        return 1
    dt = time.time() - t0

    flux = grab(r"flux\(x\)/flux\(truth\) = ([\d.eE+-]+)", r.stdout)
    mx = grab(r"max\(x\)/max\(truth\)   = ([\d.eE+-]+)", r.stdout)
    rmse = grab(r"RMSE                = ([\d.eE+-]+)", r.stdout)

    p = subprocess.run([PY, "photometry_compare.py",
                        "--recon", f"{out}/grid_00002_original_graikos.fits",
                        "--truth", TRUTH, "--out-dir", f"{out}/phot"],
                       cwd=CWD, capture_output=True, text=True)
    if p.returncode:
        print(f"{label:<28} SCORING FAILED\n{p.stderr[-1500:]}", flush=True)
        return 1
    o = p.stdout
    compl = grab(r"completeness \(matched/truth\)  =\s+([\d.]+)%", o)
    spur = grab(r"spurious    \(unmatched/recon\) =\s+([\d.]+)%", o)
    aper = grab(r"aperture flux ratio \(recon/truth\)  median = ([\d.]+)", o)
    poserr = grab(r"position error  median = ([\d.]+) px", o)

    print(f"{label:<28} {compl:6.1f}% {spur:6.1f}% {mx:7.3f} {aper:7.3f} "
          f"{flux:7.3f} {poserr:6.2f} {rmse:10.2e} {dt/60:6.1f}m", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
