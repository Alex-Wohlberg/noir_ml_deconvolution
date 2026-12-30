"""Render observed | arm | arm | ... | truth from SAVED val_recon.npy files.

    python patches_compare.py --arm "tau=0=admm_sweep_lr/D_rho2_ns2" \
                              --arm "tau=1.0=admm_sweep_lr/E_tau1.0" \
                              --out admm_sweep_lr/patches_best.png

Reuses admm_diffusion_deconvolve's display path exactly -- the same row_norm
and the same `show` -- so these panels are directly comparable to any
patches.png the solver wrote. The point is to compare tunes WITHOUT paying for
a re-run: the reconstruction is already on disk.

TWO DISPLAY RULES, both of which have previously produced wrong conclusions
and are inherited deliberately rather than reinvented here:

  * ONE asinh stretch per row, shared by every reconstruction AND the truth,
    so the arms are compared on the same scale. row_norm takes the median of
    the well-defined sigma-clipped background widths; a --sparse-tau arm has
    exact-zero background and therefore NO defined width, which is precisely
    the degenerate case row_norm's faint-source fallback exists to handle.
    Without it the truth renders as a binary on/off mask beside a textured
    recon.
  * The observed panel is EXCLUDED from that shared width and keeps its own
    stretch, because it is blurred and sits at a different peak.

Patches are picked by descending truth flux unless --indices is given, so the
default view is the bright end where the halo lives.
"""
import argparse
from pathlib import Path

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from red_pnp_deconvolve import TorchNorm, row_norm, show

DATA = Path("/home/alex/noir_ml/global/ml-decon/data/m32_sim_f555w")
IDX = [0, 31, 62, 93, 124, 155, 186, 217,
       248, 279, 310, 341, 372, 403, 434, 465]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True,
                    metavar="LABEL=RUN_DIR")
    ap.add_argument("--data-dir", type=Path, default=DATA)
    ap.add_argument("--out", type=Path,
                    default=Path("admm_sweep_lr/patches_best.png"))
    ap.add_argument("--n-show", type=int, default=6)
    ap.add_argument("--indices", type=str, default="",
                    help="comma-separated positions INTO the 16 scored "
                         "patches. Default: the brightest by truth flux.")
    args = ap.parse_args()

    arms = [(a.rsplit("=", 1)[0], Path(a.rsplit("=", 1)[1])) for a in args.arm]

    n = json.loads((args.data_dir / "norm.json").read_text())
    obs = TorchNorm(n["observed"]).inverse(torch.from_numpy(
        np.load(args.data_dir / "val_observed.npy")[IDX]).double()).numpy()[:, 0]
    truth = TorchNorm(n["ideal"]).inverse(torch.from_numpy(
        np.load(args.data_dir / "val_ideal.npy")[IDX]).double()).numpy()[:, 0]

    recons = []
    for lab, d in arms:
        p = d / "val_recon.npy"
        if not p.exists():
            raise SystemExit(f"[patches] {p} missing")
        recons.append((lab, np.load(p)[:, 0].astype(np.float64)))

    if args.indices:
        sel = [int(v) for v in args.indices.split(",")]
    else:
        sel = list(np.argsort([-truth[i].sum() for i in range(len(truth))]))
    sel = sel[:max(1, args.n_show)]

    ncol = 2 + len(recons)
    fig, ax = plt.subplots(len(sel), ncol,
                           figsize=(2.5 * ncol, 2.6 * len(sel)), squeeze=False)
    for r, i in enumerate(sel):
        nrm = row_norm([rec[i] for _, rec in recons] + [truth[i]])
        show(ax[r, 0], obs[i], f"observed (idx {IDX[i]})")
        for c, (lab, rec) in enumerate(recons, start=1):
            fr = rec[i].sum() / max(truth[i].sum(), 1e-30)
            z = 100.0 * float((rec[i] <= 0).mean())
            show(ax[r, c], rec[i], f"{lab}\nflux/truth={fr:.3f}  zero={z:.1f}%",
                 nrm)
        show(ax[r, ncol - 1], truth[i],
             f"ideal (truth)\nzero={100.0*float((truth[i] <= 0).mean()):.1f}%",
             nrm)

    fig.suptitle("one asinh stretch per row, shared by every reconstruction "
                 "and the truth (row_norm)\nobserved keeps its own stretch "
                 "(it is blurred); rows sorted by truth flux, brightest first",
                 fontsize=9, y=1.0)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    plt.close(fig)
    print(f"[patches] wrote {args.out}  "
          f"({len(sel)} patches x {len(recons)} arms)")


if __name__ == "__main__":
    main()
