"""
test_solve_frame.py

Is solve_frame.py (ONEPROC=1) bit-for-bit the old chunk loop of
run_cmd_fullframe.sh? Runs the real shell script both ways on 5 real tiles per
band, with a tiny stand-in two-filter network, a chunk size that leaves a short
last chunk, and compares every reconstruction. Then resuming: a truncated chunk
is solved again to the same numbers, and other ITERS, SEED or CHUNK are refused
by both paths. Also checks the vectorised
concentration() against the loop it replaced. About a minute on the laptop.

Usage: python test_solve_frame.py
"""
import json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import torch
import starfield as S
from cond_sample_npy import concentration, find_peaks
from train_conditional_diffusion import build_model

HERE = Path(__file__).resolve().parent; ML = Path(os.environ.get("ML_DECON", "/home/alex/noir_ml/global/ml-decon")); PY = sys.executable


def loop(img, peaks):                       # the version before 2026-12-29
    v = []
    for b, i, j in peaks:
        box = img[b, i-2:i+3, j-2:j+3]
        if box.size == 25 and box.sum() > 0: v.append(box[2, 2]/box.sum())
    return float(np.mean(v)) if v else float("nan")


def tiny_network(path, arm):
    torch.manual_seed(3); m = build_model("flat", channels=16, dilations=(1, 2), norm="none", cond_channels=3)
    torch.nn.init.normal_(m.tail.weight, std=.02)
    torch.save(dict(model_state=m.state_dict(), ema_state=m.state_dict(), dataset_norm=S.NORM[0], dataset_norms=S.NORM, cross_band=arm, p_uncond=0.,
                    arch=dict(kind="flat", channels=16, dilations=[1, 2], t_dim=128, in_channels=4, norm="none"), diffusion=dict(timesteps=1000, schedule="cosine")), path)


def main():
    torch.set_num_threads(2); ok = True
    r = np.random.default_rng(0); im = r.gamma(.3, 100, (4, 40, 40)); im[1] -= 40; pk = find_peaks(im)+[(0, 0, 5), (1, 39, 39), (2, 2, 37), (3, 1, 1), (3, 37, 2)]
    d = abs(concentration(im, pk)-loop(im, pk)); same = d < 1e-13 and np.isnan(concentration(im, [])); ok &= same; print(f"concentration: difference {d:.1e} over {len(pk)} peaks  {'PASS' if same else 'FAIL'}")
    with tempfile.TemporaryDirectory() as t:
        t = Path(t); tiny_network(t/"net.pt", "cross")
        for b in S.BANDS:
            src = ML/f"data/m32_fullj_sc_{b}"; dst = t/f"data/m32_fullj_sc_{b}"; dst.mkdir(parents=True)
            for f in ("norm.json", "meta.json"): shutil.copy(src/f, dst/f)
            for c in ("observed", "ideal"): np.save(dst/f"val_{c}.npy", np.load(src/f"val_{c}.npy", mmap_mode="r")[[0, 40, 90, 150, 255]])
        env = dict(os.environ, PY=PY, ML_DECON=str(t), MYCODE=str(HERE), PRIOR="joint", CK_JOINT=str(t/"net.pt"), CROSS="1", TAG="_sc", SCALE435="0.745", SCALE555="0.9224", ITERS="12", CHUNK="2", SEED="4", OMP_NUM_THREADS="2")
        # the two paths are independent: run them side by side
        run = {k: subprocess.Popen(["bash", "run_cmd_fullframe.sh", "solve"], cwd=HERE, env=dict(env, OUT=str(t/k), **x), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for k, x in (("old", {}), ("new", {"ONEPROC": "1"}))}
        for k, q in run.items():
            o = q.communicate()[0]
            if q.returncode: print(o[-3000:]); [print(f.read_text()[-1500:]) for f in sorted((t/k).rglob("*.log"))[:1]]; raise SystemExit(f"{k} path failed")
        for b in S.BANDS:
            a, c = (np.load(t/k/b/"val_recon.npy") for k in ("old", "new")); same = a.shape == (5, 1, 128, 128) and np.array_equal(a, c); ok &= same
            print(f"{b}: reconstruction {a.shape} identical: {same}, spread {a.std():.3g}  {'PASS' if same else 'FAIL'}")
            for s in ("0000", "0002", "0004"):
                x, y = ((t/k/b/f"chunk_{s}.log").read_text() for k in ("old", "new")); g = lambda q: [l for l in q.splitlines() if l.lstrip().startswith(("it ", "[fwd]", "[cross]"))]
                if g(x) != g(y) or not g(x): ok = False; print(f"{b} chunk {s}: logs differ  FAIL"); print("\n".join(g(x)[:4]+g(y)[:4]))
        # resuming, in the finished folders
        def go(k, **x): q = subprocess.run(["bash", "run_cmd_fullframe.sh", "solve"], cwd=HERE, env=dict(env, OUT=str(t/k), **(dict(ONEPROC="1") if k == "new" else {}), **x), capture_output=True, text=True); return q.returncode, q.stdout+q.stderr
        f = t/"new/f435w/chunk_0002/val_recon.npy"; whole = np.load(t/"new/f435w/val_recon.npy"); raw = f.read_bytes(); f.write_bytes(raw[:len(raw)//3]); c, o = go("new"); same = c == 0 and np.array_equal(whole, np.load(t/"new/f435w/val_recon.npy")); ok &= same; print(f"truncated chunk solved again to the same numbers  {'PASS' if same else 'FAIL '+o[-800:]}")
        f = t/"old/f435w/chunk_0002/val_recon.npy"; f.write_bytes(raw[:len(raw)//3]); c, o = go("old"); good = c != 0 and "incomplete" in o; f.write_bytes(raw); ok &= good; print(f"old loop stops at a truncated chunk and names it  {'PASS' if good else 'FAIL '+o[-800:]}")
        jobs = [(k, x) for k in ("old", "new") for x in (dict(ITERS="13"), dict(SEED="5"), dict(CHUNK="1"))]
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(3) as ex: res = list(ex.map(lambda j: go(j[0], **j[1]), jobs))
        for (k, x), (c, o) in zip(jobs, res): good = c != 0 and "REFUSING" in o; ok &= good; print(f"{k} path refuses to resume with {x}  {'PASS' if good else 'FAIL '+o[-800:]}")
    print("ALL PASSED" if ok else "FAILED"); sys.exit(not ok)


if __name__ == "__main__": main()
