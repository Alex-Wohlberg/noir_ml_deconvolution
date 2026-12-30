"""flat-normless vs unet-b32 as ADMM priors: convergence and crowded photometry.

    python arch_ab_diagnose.py [--out admm_arch_ab]

Both arms ran through admm_diffusion_deconvolve.py with BYTE-IDENTICAL solver
settings (the admm_f555_skyaug.sh config: gain 0.809, --sky auto, sparse-tau 0,
rho 0.1, eta 0, avg-last 10, ns8, t-max 55, 200 iters) on the same 16 strided
m32_sim_f555w val patches. Only --ckpt differs, so anything below is the prior.

TWO QUESTIONS, because they are the two the prior is supposed to help with and
they can disagree:

1. CONVERGENCE. Does the prior get the solver to a good data residual, and how
   fast? Read from history.npz, which records the data/primal/dual residuals
   every iteration. The headline is iterations-to-threshold, not the final
   value: these residuals provably do NOT converge (the denoiser is not a
   proximal operator of any convex function, which is why --avg-last exists),
   so "final residual" is a sample of a wandering sequence and the trajectory
   is the honest object.

   NOTE the target. The truth's OWN data residual is the floor -- the forward
   model is imperfect, so driving the residual BELOW the truth's means fitting
   noise, not reconstructing better. Both arms are scored on |resid - truth's|,
   matched rather than minimized.

2. CROWDED PHOTOMETRY. Per-star flux ratios in a tight 3x3 aperture, split by
   LOCAL CROWDING -- the number of catalogue peaks within 8 px. A prior that
   helps only in the sparse regime is not helping with the actual problem:
   every one of these patches is confusion-limited. The aggregate number can
   sit at 1.00 while the crowded decile is 40% wrong in one direction and the
   sparse decile 40% wrong in the other, so the split is the point.

   Completeness/purity is deliberately NOT the headline. It is scored over
   matched detections only, so a method that detects more inflates its own
   scatter by selection -- quote real/false counts alongside anything else.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import solver_metrics as sm
from red_pnp_deconvolve import TorchNorm

DATA = Path("/home/alex/noir_ml/global/ml-decon/data/m32_sim_f555w")
IDX = [0, 31, 62, 93, 124, 155, 186, 217,
       248, 279, 310, 341, 372, 403, 434, 465]
ARMS = [("flat normless", "admm_f555_skyaug/normless"),
        ("unet b32", "admm_arch_ab/unet_b32")]


def crowding(peaks, radius=8):
    """Neighbours within `radius` px, per peak, counted within its own patch."""
    out = []
    by_patch = {}
    for b, i, j in peaks:
        by_patch.setdefault(b, []).append((i, j))
    for b, i, j in peaks:
        pts = by_patch[b]
        out.append(sum(1 for (y, x) in pts
                       if (y - i) ** 2 + (x - j) ** 2 <= radius ** 2) - 1)
    return np.asarray(out)


def per_star(img, truth, peaks, ap=1):
    r, keep = [], []
    for k, (b, i, j) in enumerate(peaks):
        t = truth[b, i - ap:i + ap + 1, j - ap:j + ap + 1].sum()
        if t > 0:
            r.append(img[b, i - ap:i + ap + 1, j - ap:j + ap + 1].sum() / t)
            keep.append(k)
    return np.asarray(r), np.asarray(keep, int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("admm_arch_ab"))
    ap.add_argument("--radius", type=int, default=8)
    ap.add_argument("--arm", action="append", metavar="LABEL=RUN_DIR",
                    help="override the default pair. The paired bootstrap in "
                         "section 2b needs EXACTLY TWO arms; with more, the "
                         "tables still print but the significance test is "
                         "skipped, and a table without it has already been "
                         "misread once in this project.")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    global ARMS
    if args.arm:
        # rsplit, not split: labels routinely carry an '=' ("tau=2.0") while
        # run directories do not, so the LAST '=' is the separator.
        ARMS = [(a.rsplit("=", 1)[0], a.rsplit("=", 1)[1]) for a in args.arm]

    n = json.loads((DATA / "norm.json").read_text())
    truth = TorchNorm(n["ideal"]).inverse(
        torch.from_numpy(np.load(DATA / "val_ideal.npy")[IDX]).double()
    ).numpy()[:, 0]
    peaks = sm.find_peaks(truth)
    ipk = sm.interior_peaks(peaks, *truth.shape[1:])
    crowd = crowding(ipk, args.radius)

    arms = []
    for lab, d in ARMS:
        p = Path(d) / "val_recon.npy"
        if not p.exists():
            print(f"[skip] {p} missing -- has that arm finished?")
            continue
        rec = np.load(p)[:, 0].astype(np.float64)
        h = np.load(Path(d) / "history.npz")
        arms.append((lab, rec, h))
    if len(arms) < 2:
        raise SystemExit("need both arms")

    # ---------------------------------------------------------- convergence
    # The truth's own data residual: the floor the forward model allows.
    print("=" * 78)
    print("1. CONVERGENCE  (residuals do NOT converge by construction --")
    print("   read the trajectory and the iterations-to-threshold, not the end)")
    print("=" * 78)
    hdr = (f"{'arm':<16}{'data@10':>10}{'data@50':>10}{'data@200':>10}"
           f"{'best':>9}{'it@best':>9}{'last50 rms':>12}")
    print(hdr); print("-" * len(hdr))
    for lab, _, h in arms:
        d = h["data"]
        tail = d[-50:]
        print(f"{lab:<16}{d[9]:>10.4f}{d[49]:>10.4f}{d[-1]:>10.4f}"
              f"{d.min():>9.4f}{int(d.argmin()):>9d}"
              f"{float(tail.std()):>12.2e}")
    print("\n  last50 rms = spread of the final 50 iterates. LARGER means the")
    print("  solver is wandering more, which --avg-last 10 then has to absorb.")

    for key, name in [("prim", "primal ||x-z||"), ("dual", "dual")]:
        print(f"\n  {name}:  " + "   ".join(
            f"{lab} {h[key][-1]:.3e}" for lab, _, h in arms))

    # -------------------------------------------------------- photometry
    print("\n" + "=" * 78)
    print("2. PHOTOMETRY, split by local crowding "
          f"(neighbours within {args.radius} px)")
    print("=" * 78)
    rows = []
    for lab, rec, _ in arms:
        r, keep = per_star(rec, truth, ipk)
        c = crowd[keep]
        rows.append((lab, r, c))

    # shared bins so the arms are compared on the SAME stars
    edges = [0, 1, 3, 6, 10**6]
    names = ["isolated (0)", "2-4 (1-2)", "5-7 (3-5)", "crowded (6+)"]
    hdr = (f"{'arm':<16}{'regime':<16}{'n':>6}{'median':>9}"
           f"{'scatter':>9}{'w/in10%':>9}{'w/in20%':>9}")
    print(hdr); print("-" * len(hdr))
    for lab, r, c in rows:
        for k, nm in enumerate(names):
            m = (c >= edges[k]) & (c < edges[k + 1])
            if m.sum() < 5:
                continue
            v = r[m]
            lo, hi = np.percentile(v, [16, 84])
            print(f"{lab:<16}{nm:<16}{m.sum():>6}{np.median(v):>9.3f}"
                  f"{(hi-lo)/2:>9.3f}"
                  f"{100*(np.abs(v-1)<=.10).mean():>9.1f}"
                  f"{100*(np.abs(v-1)<=.20).mean():>9.1f}")
        print()

    print("  median 1.000 = unbiased. scatter = (p84-p16)/2, the per-star")
    print("  spread; this is the number the science depends on.\n")

    # ---- is any of that real? --------------------------------------------
    # The bins above hold 5-44 stars. Differences of 0.05 in a median look
    # convincing in a table and are nothing at that n, so the split is scored
    # by a PAIRED bootstrap: both arms measure the SAME stars, so resampling
    # stars (not arms) cancels the star-to-star variation and tests only the
    # arm difference. Without this the crowded bin reads as a clear unet win.
    if len(rows) == 2:
        (la, ra, ca), (lb, rb, cb) = rows
        if len(ra) == len(rb):
            rng = np.random.default_rng(0)
            print("=" * 78)
            print(f"2b. IS IT REAL?  paired bootstrap, {lb} minus {la}")
            print("=" * 78)
            for lo, hi, nm in [(0, 1, "isolated"), (1, 3, "2-4 neighbours"),
                               (0, 10 ** 6, "ALL")]:
                m = (ca >= lo) & (ca < hi)
                if m.sum() < 5:
                    continue
                a, b = ra[m], rb[m]

                def spread(v):
                    p = np.percentile(v, [16, 84])
                    return (p[1] - p[0]) / 2

                bm, bs = [], []
                for _ in range(4000):
                    k = rng.integers(0, m.sum(), m.sum())
                    bm.append(np.median(b[k]) - np.median(a[k]))
                    bs.append(spread(b[k]) - spread(a[k]))
                for what, obs, bt in [("median", np.median(b) - np.median(a), bm),
                                      ("scatter", spread(b) - spread(a), bs)]:
                    l, h = np.percentile(bt, [2.5, 97.5])
                    tag = "SIGNIFICANT" if l * h > 0 else "consistent with 0"
                    print(f"  {nm:<16} n={m.sum():>3}  {what:<8}{obs:+.3f}"
                          f"  95% CI [{l:+.3f},{h:+.3f}]  {tag}")
            print()

    # ------------------------------------------------------------ aggregate
    print("=" * 78)
    print("3. AGGREGATE  (for reference -- the split above is the real result)")
    print("=" * 78)
    keys = ["concentration", "floor_frac", "flux_ratio", "phot_median",
            "phot_scatter", "phot_within10", "interior_rmse"]
    hdr = f"{'arm':<16}" + "".join(f"{k[:12]:>14}" for k in keys)
    print(hdr); print("-" * len(hdr))
    for lab, rec, _ in arms:
        m = sm.evaluate(rec, truth, peaks)
        print(f"{lab:<16}" + "".join(f"{m[k]:>14.4f}" for k in keys))
    print(f"\n  {'truth':<16}" + "".join(
        f"{sm.evaluate(truth, truth, peaks)[k]:>14.4f}" for k in keys))
    print("\n  The truth row is the target for flux_ratio/phot_median (1.0) and")
    print("  for floor_frac -- MATCH it, do not maximize it.")


if __name__ == "__main__":
    main()
