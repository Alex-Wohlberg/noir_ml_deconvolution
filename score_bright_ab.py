#!/usr/bin/env python3
"""
score_bright_ab.py

Score arms of the bright-end scatter A/B on one common patch set.

Reports, per arm, the quantities the bright-end question actually turns on:

  std(dz)     the peak-pixel error in NORMALIZED units. This is the primitive:
              the asinh Jacobian is ~14.47 mag per normalized unit at the bright
              end, so everything else here is std(dz) times a constant. It is
              also the quantity the mechanism predicts -- std(dz) ~ eps_err *
              sigma(t_min) -- so it is what discriminates the two levers.
  bright std  3x3 box dmag over sources brighter than --bright-mag. Comparable
              to the crowding floor and to photometry_benchmark's binned.csv.
  MAD         the same, robust. std/MAD >> 1 means the tail is doing the work.
  tail %      fraction of bright sources beyond 3x MAD.

AND the costs, because scatter must never be quoted alone:

  compl / purity / real / false    trap 3: a scatter win bought with false
                                   sources is not a win.
  floor%                           trap 1: MATCH the truth's 7.18%, do not
                                   minimize it.

DETECTION IS AT THE TRUTH'S ABSOLUTE CUT for every arm (trap 2), so a sparser
arm cannot award itself a deeper threshold.

Run:
    python score_bright_ab.py
    python score_bright_ab.py --bright-mag -2.79 --indices 0:32
"""
import argparse
import json
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/alex/noir_ml/mycode")
from red_pnp_deconvolve import TorchNorm, parse_indices          # noqa: E402
from benchmark_eval import (detect_and_measure, sky_stats,       # noqa: E402
                            match_catalogues)

DATA = "/home/alex/noir_ml/global/ml-decon/data/m31bK50"
DEFAULT_ARMS = [
    ("baseline  t_min=5 avg2", "admm_m31bK50_C_wide_256/val_recon.npy"),
    ("A  t_min=1 avg2",        "ab_tmin1/val_recon.npy"),
    ("B  t_min=5 avg20",       "ab_avglast20/val_recon.npy"),
]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--indices", default="0:32")
    p.add_argument("--bright-mag", type=float, default=-1.5)
    p.add_argument("--nsigma", type=float, default=3.0)
    p.add_argument("--edge", type=int, default=4)
    p.add_argument("--arm", action="append", default=None,
                   help="label=path/to/val_recon.npy (repeatable)")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    n = json.loads(open(DATA + "/norm.json").read())
    tn = TorchNorm(n["ideal"])
    ide = np.load(DATA + "/val_ideal.npy")
    idx = parse_indices(a.indices, len(ide))
    tru = tn.inverse(torch.from_numpy(ide[idx]).to(torch.float64)).numpy()[:, 0]
    fwd = lambda v: float(tn.forward(torch.tensor(
        [[[[float(v)]]]], dtype=torch.float64)).item())

    arms = ([tuple(s.split("=", 1)) for s in a.arm] if a.arm else DEFAULT_ARMS)

    print(f"m31bK50 patches {a.indices} ({len(idx)}), detection at the TRUTH's "
          f"absolute cut, bright = instrumental mag < {a.bright_mag:+.1f}")
    hdr = (f"{'arm':26s}{'n_br':>6s}{'std dmag':>10s}{'MAD':>8s}{'tail%':>7s}"
           f"{'std dz':>9s}{'compl':>8s}{'purity':>8s}{'false':>7s}{'floor%':>8s}")
    print(hdr); print("-" * len(hdr))
    print(f"{'truth (reference)':26s}{'':>6s}{'':>10s}{'':>8s}{'':>7s}{'':>9s}"
          f"{'':>8s}{'':>8s}{'':>7s}{7.18:7.2f}%")

    for lab, path in arms:
        try:
            rec = np.load(path)
        except FileNotFoundError:
            print(f"{lab:26s}  (not on disk yet: {path})")
            continue
        rec = rec[:, 0] if rec.ndim == 4 else rec
        # the baseline file covers a SUPERSET of the patch set -- take the same
        # rows, never a different scene (per-patch completeness spans 77.7-87.3%)
        if len(rec) > len(tru):
            rec = rec[idx]
        assert len(rec) == len(tru), f"{lab}: {len(rec)} vs {len(tru)}"

        tm, dm, dz = [], [], []
        nin = nre = ndet = 0
        for k in range(len(tru)):
            ip, ifx = detect_and_measure(tru[k], a.nsigma, a.edge, 3)
            sky_t, sig_t = sky_stats(tru[k])
            sky_i, sig_i = sky_stats(rec[k])
            ns = (sky_t + a.nsigma * sig_t - sky_i) / max(sig_i, 1e-30)
            mp, mfx = detect_and_measure(rec[k], ns, a.edge, 3)
            nin += len(ifx); ndet += len(mp)
            if not len(ifx) or not len(mp):
                continue
            for i, j in match_catalogues(ip, ifx, mp, mfx, 1.0):
                nre += 1
                if ifx[i] <= 0 or mfx[j] <= 0:
                    continue
                tm.append(-2.5 * np.log10(ifx[i]))
                dm.append(-2.5 * np.log10(mfx[j] / ifx[i]))
                dz.append(fwd(rec[k][int(mp[j, 1]), int(mp[j, 0])])
                          - fwd(tru[k][int(ip[i, 1]), int(ip[i, 0])]))
        tm, dm, dz = map(np.asarray, (tm, dm, dz))
        B = tm < a.bright_mag
        med = np.median(dm[B])
        mad = 1.4826 * np.median(np.abs(dm[B] - med))
        tail = 100.0 * float((np.abs(dm[B] - med) > 3 * mad).mean())
        print(f"{lab:26s}{B.sum():6d}{np.std(dm[B]):10.4f}{mad:8.4f}{tail:7.1f}"
              f"{np.std(dz[B]):9.5f}{100 * nre / nin:7.1f}%"
              f"{100 * nre / ndet:7.1f}%{ndet - nre:7d}"
              f"{100 * float((rec <= 0).mean()):7.2f}%")

    print("\nthe predicted Olsen crowding floor near the bright end is ~0.029 mag; "
          "the core (std minus the tail) was already 0.034 at baseline")


if __name__ == "__main__":
    main()
