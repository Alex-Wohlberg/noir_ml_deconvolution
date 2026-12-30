"""
solve_frame.py

Runs the chunked full-frame solve of ONE band in ONE process.

run_cmd_fullframe.sh used to start Python three times per chunk (the strip's sky,
the solver, and for each of them the imports), reload the network every time and
draw 32-row figures that nobody opens. This does the same chunks with the
UNCHANGED solver, admm_diffusion_deconvolve.main(): same arguments, same seeds,
same files, same log per chunk, so the reconstruction is bit-for-bit the one the
old loop gives (test_solve_frame.py checks that).

Resuming: a chunk is solved in part_XXXX and renamed to chunk_XXXX when complete,
so a killed job never leaves half a chunk behind. Before anything runs, every
finished chunk is compared with the settings asked for now; another ITERS, SEED,
CHUNK, network or switch stops the run instead of quietly mixing two solves.
--check-only does just that comparison (the old loop of run_cmd_fullframe.sh uses it).

The solver file itself is not edited because preflight.sh requires it to stay
identical to its copy in ml-decon.

Off by default, because they change the last digits of the network's output and
have not been judged on a GPU yet (bench_gpu.slurm measures them):
  --amp bf16|fp16     half-precision convolutions
  --channels-last     memory layout
  --compile           torch.compile
  --cudnn-benchmark   let cuDNN pick its fastest convolution

Usage (run_cmd_fullframe.sh calls it when ONEPROC=1):
  python solve_frame.py --data-dir D --out OUT/f435w --chunk 32 --sky0 meta --med0 meta \\
      -- --prior cond --split val --split-norms ... --ckpt CK --psf-file P
Everything after "--" goes to the solver. --indices, --sky, --data-dir and
--out-dir are filled in here.
"""
import argparse, contextlib, functools, json, sys, time, traceback
from pathlib import Path
import numpy as np
import torch
from astropy.stats import sigma_clipped_stats
import admm_diffusion_deconvolve as admm
from red_pnp_deconvolve import TorchNorm


def strip_sky(data_dir, s, e, sky0, med0, add):
    """Sky of tiles s:e, as the inline script in run_cmd_fullframe.sh computes it."""
    n = json.loads((data_dir/"norm.json").read_text()); m = json.loads((data_dir/"meta.json").read_text())["normalization"]
    z = np.load(data_dir/"val_observed.npy", mmap_mode="r")[s:e]
    flux = TorchNorm(n["observed"]).inverse(torch.from_numpy(np.asarray(z)).double()).numpy()
    med = sigma_clipped_stats(flux, sigma=3.0, maxiters=5)[1]
    if sky0 == "meta": sky0, ref = m["sky_sparse"], n["observed"]["median"]
    else: sky0, ref = float(sky0), m["scale_a"]*(float(med0)-m["observed_clipped_median"])+n["observed"]["median"]
    return f"{sky0+(med-ref)+float(add):.3f}"


class _NoFigures:
    """Stands in for pyplot and its axes: accepts anything, draws nothing."""
    def __getattr__(self, name): return self
    def __call__(self, *a, **k): return self
    def __getitem__(self, i): return self
    def __iter__(self): return iter((self, self))      # fig, ax = plt.subplots(...)


def requested(passed):
    """Solver arguments as {name: value}, a bare flag being True. Those that cannot change the stars are left out."""
    o = {}
    for i, w in enumerate(passed):
        if w.startswith("--"): v = passed[i+1] if i+1 < len(passed) and not passed[i+1].startswith("--") else True; o[w[2:].replace("-", "_")] = v
    return {k: v for k, v in o.items() if k not in ("no_fits", "n_show", "log_every")}


def same(a, b):
    try: return float(a) == float(b)
    except (TypeError, ValueError): return str(a) == str(b)


def finished(d, n):
    """True if folder d holds a complete reconstruction of n tiles; a truncated file or another number of tiles is not complete."""
    try: return len(np.load(d/"val_recon.npy")) == n
    except (OSError, ValueError, EOFError): return False


def differences(d, s, e, want, switches):
    """What a finished chunk was made with that is not what is asked for now."""
    f = d/"config.json"
    if not f.exists(): return ["no config.json, so its settings are unknown"]
    c = json.loads(f.read_text()); w = {"cross_data_dir": None, "renoise": False, "net_float64": False, "fit_gain_sky": False, "nonneg": False, **want, "indices": f"{s}:{e}"}
    out = [f"{k}: chunk has {c.get(k)}, asked for {v}" for k, v in w.items() if not same(c.get(k), v)]
    g = d/"switches.json"; made = json.loads(g.read_text()) if g.exists() else {}
    return out+[f"{k}: chunk has {made.get(k, 'off')}, asked for {v}" for k, v in switches.items() if made.get(k, "off") != v]


def check_resume(out, N, chunk, want, switches, whole=False):
    """Stop if any finished chunk belongs to another run. Unfinished ones are solved again (the old loop cannot: whole=True stops for them)."""
    ranges = {f"chunk_{s:04d}": (s, min(s+chunk, N)) for s in range(0, N, chunk)}; bad = []
    for d in sorted(p for p in out.glob("chunk_*") if p.is_dir() and (p/"val_recon.npy").exists()):
        if d.name not in ranges: bad.append(f"{d.name}: not a chunk of {N} tiles in steps of {chunk}"); continue
        s, e = ranges[d.name]; diff = differences(d, s, e, want, switches)
        if whole and not finished(d, e-s): diff = diff+["val_recon.npy is incomplete, move this folder away"]
        if diff: bad.append(f"{d.name}: "+"; ".join(diff))
    if bad: raise SystemExit("REFUSING to resume in "+str(out)+", it holds chunks of another run. Use a new OUT.\n  "+"\n  ".join(bad[:5])+(f"\n  and {len(bad)-5} more" if len(bad) > 5 else ""))


def patch_solver(a):
    load = functools.lru_cache(maxsize=1)(admm.load_checkpoint)

    @functools.lru_cache(maxsize=1)
    def prepared(path, device, weights, dtype):
        model, T, ck = load(path, device, weights=weights, dtype=dtype)
        if a.channels_last: model = model.to(memory_format=torch.channels_last)
        if a.compile: model = torch.compile(model)
        return model, T, ck

    admm.load_checkpoint = lambda path, device, weights="ema", dtype=torch.float32: prepared(path, device, weights, dtype)
    if not a.figures: admm.plt = _NoFigures(); admm.show = lambda *x, **k: None; admm.row_norm = lambda *x, **k: None


def main():
    argv = sys.argv[1:]; cut = argv.index("--") if "--" in argv else len(argv)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--chunk", type=int, default=32); p.add_argument("--sky0", default="meta"); p.add_argument("--med0", default="meta"); p.add_argument("--sky-add", default="0")
    p.add_argument("--figures", action="store_true", help="draw patches.png and convergence.png as before")
    p.add_argument("--amp", choices=["off", "bf16", "fp16"], default="off"); p.add_argument("--channels-last", action="store_true")
    p.add_argument("--compile", action="store_true"); p.add_argument("--cudnn-benchmark", action="store_true"); p.add_argument("--check-only", action="store_true")
    a = p.parse_args(argv[:cut]); passed = argv[cut+1:]
    for f in ("--indices", "--sky", "--data-dir", "--out-dir"):
        if f in passed: raise SystemExit(f"{f} is set by solve_frame.py; do not pass it on")
    switches = {k: str(getattr(a, k)) if getattr(a, k) else "off" for k in ("amp", "channels_last", "compile", "cudnn_benchmark")}; N = len(np.load(a.data_dir/"val_observed.npy", mmap_mode="r"))
    check_resume(a.out, N, a.chunk, dict(requested(passed), data_dir=str(a.data_dir)), switches, whole=a.check_only)
    if a.check_only: return
    torch.backends.cudnn.benchmark = a.cudnn_benchmark
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    amp = lambda: (contextlib.nullcontext() if a.amp == "off" else torch.autocast(dev, dtype=torch.bfloat16 if a.amp == "bf16" else torch.float16))
    patch_solver(a); a.out.mkdir(parents=True, exist_ok=True)
    for s in range(0, N, a.chunk):
        e = min(s+a.chunk, N); d = a.out/f"chunk_{s:04d}"
        if finished(d, e-s): print(f"  [{s}:{e}] done, skipping", flush=True); continue
        sky = strip_sky(a.data_dir, s, e, a.sky0, a.med0, a.sky_add); t0 = time.time(); part = a.out/f"part_{s:04d}"
        sys.argv = ["admm_diffusion_deconvolve.py", "--indices", f"{s}:{e}", "--sky", sky, "--data-dir", str(a.data_dir), "--out-dir", str(part), *passed]
        with open(f"{d}.log", "w") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            print(f"[solve_frame] amp={a.amp} channels_last={a.channels_last} compile={a.compile} cudnn_benchmark={a.cudnn_benchmark}"
                  + ("" if a.figures else "; figures are off, so the 'Wrote ... patches.png' line below does not apply"))
            ok = False
            try:
                with amp(): admm.main()
                ok = True
            except (Exception, SystemExit): traceback.print_exc()
        if not ok: print(f"  CHUNK {s} FAILED -- see {d}.log", file=sys.stderr); sys.exit(1)
        if not finished(part, e-s): print(f"  CHUNK {s}: the solver ended without {e-s} complete tiles in {part}", file=sys.stderr); sys.exit(1)
        (part/"switches.json").write_text(json.dumps(switches))
        if d.exists(): d.rename(a.out/f"incomplete_{s:04d}_{int(time.time())}")       # half-written by the old loop; kept, not deleted
        part.rename(d); print(f"  [{s}:{e}] sky={sky} -> {d}  {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__": main()
