#!/usr/bin/env python3
"""
diag_blend_information.py

BEFORE building a deblending constraint, ask whether the data can support one.

diag_flux_cloud.py showed that ~29% of matched sources -- concentrated at
mag ~ -8 -- are merged into a brighter truth neighbour at median 2.83 px, and
that the LF trough at -8.5..-6.5 is those same sources. The obvious next move
is a deblending term in the solver. But a constraint can only recover what the
MEASUREMENT distinguishes. If the observed frame cannot tell a close pair from
a single merged source, no regulariser will, and the honest output is a
completeness curve that declares the band unusable.

So: for every blended truth pair, compare the two forward models

    m2   both sources at their true positions and fluxes   (the truth)
    m1   both fluxes collapsed onto the brighter position  (what we produce)

and measure the log-likelihood penalty for choosing m1:

    dchi2 = sum_pixels ( A m2 - A m1 )^2 / sigma^2

This is the matched-filter SNR^2 of the splitting signature. dchi2 >> 1 means
the information is in the data and the solver is leaving it on the table;
dchi2 ~ 1 means the pair is below the confusion limit of this operator and the
merge is the CORRECT inference.

Two sigmas are reported, and the gap between them is the whole point:

  PHOTON    the background sigma of the observed patch. The optimistic bound --
            what a perfect forward model would give you.
  RESIDUAL  the local RMS of |b - A*truth|. The real one. This project has
            measured the truth's own forward residual at ~0.45-0.47 relative,
            i.e. the operator explains only ~60% of the measurement, so model
            error and not photon noise sets the floor. Reading dchi2 against
            the photon sigma alone would repeat the "minimise the residual"
            trap recorded in CLAUDE.md 6.2.

Run:
    python diag_blend_information.py \
        --data-dir /home/alex/noir_ml/global/ml-decon/data/m32_sim_f555w \
        --indices 0:8 --psf psf_m32sim_f555w.fits
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from red_pnp_deconvolve import TorchNorm, load_kernel, parse_indices
from benchmark_eval import detect_and_measure, sky_stats

WIN = 6          # half-width of the local window the dchi2 is summed over
PAIR_MAX = 4.0   # a "blend" is a brighter truth neighbour within this radius


def conv(img, psf):
    """Circular convolution by the unit-sum PSF, matching the solver's operator."""
    K = np.fft.rfft2(np.fft.ifftshift(psf), s=img.shape)
    return np.fft.irfft2(K * np.fft.rfft2(img), s=img.shape)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--indices", default="0:8")
    p.add_argument("--psf", required=True)
    p.add_argument("--nsigma", type=float, default=3.0)
    p.add_argument("--edge", type=int, default=4)
    p.add_argument("--out-dir", type=Path, default=Path("flux_cloud_diag"))
    p.add_argument("--matched", action="append", default=[], metavar="LABEL=NPZ",
                   help="a diag_flux_cloud.py .npz, to overlay that method's "
                        "measured completeness on the ceiling. Repeatable. "
                        "Must have been produced with the SAME --nsigma/--edge "
                        "or the two catalogues are not the same catalogue")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    n = json.loads((a.data_dir / "norm.json").read_text())
    ide_raw = np.load(a.data_dir / f"{a.split}_ideal.npy")
    obs_raw = np.load(a.data_dir / f"{a.split}_observed.npy")
    idx = parse_indices(a.indices, len(ide_raw))
    ide = TorchNorm(n["ideal"]).inverse(
        torch.from_numpy(ide_raw[idx]).to(torch.float64)).numpy()[:, 0]
    obs = TorchNorm(n["observed"]).inverse(
        torch.from_numpy(obs_raw[idx]).to(torch.float64)).numpy()[:, 0]
    psf = np.asarray(load_kernel(a.psf), np.float64)
    psf = psf / psf.sum()

    rows = []
    for k in range(len(idx)):
        T, B = ide[k], obs[k]
        _, sig_ph = sky_stats(B)
        resid = np.abs(B - conv(T, psf))            # the truth's OWN residual
        ip, ifx = detect_and_measure(T, a.nsigma, a.edge, 3)
        H, W = T.shape
        for i in range(len(ip)):
            x, y = int(ip[i][0]), int(ip[i][1])
            d = np.hypot(ip[:, 0] - x, ip[:, 1] - y)
            d[i] = np.inf
            near = np.where((d < PAIR_MAX) & (ifx > ifx[i]))[0]
            if not len(near):
                # not a blend: nothing to merge it into, so it is recoverable
                # as far as this test is concerned. Recorded so the ceiling
                # below is over the WHOLE catalogue, not just the pairs.
                rows.append(dict(sep=np.nan, faint=ifx[i], bright=np.nan,
                                 ratio=np.nan, is_blend=0.0,
                                 dchi2_photon=np.inf, dchi2_residual=np.inf))
                continue
            j = near[np.argmin(d[near])]            # the nearest brighter one
            bx, by = int(ip[j][0]), int(ip[j][1])
            sep = float(np.hypot(bx - x, by - y))

            # m2: this pair as the truth has it. m1: both fluxes on the brighter
            # position. Everything else in the patch is common and cancels.
            m2 = np.zeros_like(T)
            m2[y, x], m2[by, bx] = ifx[i], ifx[j]
            m1 = np.zeros_like(T)
            m1[by, bx] = ifx[i] + ifx[j]
            diff = conv(m2 - m1, psf)

            y0, y1 = max(by - WIN, 0), min(by + WIN + 1, H)
            x0, x1 = max(bx - WIN, 0), min(bx + WIN + 1, W)
            dsub = diff[y0:y1, x0:x1]
            sig_loc = max(float(np.sqrt(np.mean(resid[y0:y1, x0:x1] ** 2))), 1e-12)
            rows.append(dict(
                sep=sep, faint=ifx[i], bright=ifx[j], is_blend=1.0,
                ratio=float(ifx[i] / max(ifx[j], 1e-30)),
                dchi2_photon=float(np.sum(dsub ** 2) / sig_ph ** 2),
                dchi2_residual=float(np.sum(dsub ** 2) / sig_loc ** 2)))

    d = {key: np.array([r[key] for r in rows]) for key in rows[0]}
    mag = -2.5 * np.log10(np.maximum(d["faint"], 1e-30))
    np.savez(a.out_dir / "blend_information.npz", mag=mag, **d)
    bl = d["is_blend"] > 0
    d = {k: v[bl] if k != "_" else v for k, v in d.items()}   # pair stats only
    mag_all, mag = mag, mag[bl]

    print(f"\n{bl.sum()} blended truth pairs of {bl.size} truth sources "
          f"({100*bl.mean():.1f}%; brighter neighbour < {PAIR_MAX} px)")
    print(f"median separation {np.median(d['sep']):.2f} px, "
          f"median flux ratio faint/bright {np.median(d['ratio']):.3f}")
    print("\ndchi2 = the log-likelihood penalty for merging the pair.")
    print("  < 1     the merge is the CORRECT inference; no constraint can help")
    print("  1 - 9   marginal")
    print("  > 9     3-sigma+ splitting signature; the solver is losing it\n")
    print(f"{'faint mag':>10} {'n':>6} {'sep':>6} "
          f"{'dchi2 photon':>14} {'dchi2 residual':>15} {'frac>9 resid':>13}")
    for lo, hi in zip(np.arange(-11, -5.9, 0.75), np.arange(-10.25, -5.15, 0.75)):
        m = (mag >= lo) & (mag < hi)
        if m.sum() < 3:
            continue
        print(f"{0.5*(lo+hi):+10.2f} {m.sum():6d} {np.median(d['sep'][m]):6.2f} "
              f"{np.median(d['dchi2_photon'][m]):14.1f} "
              f"{np.median(d['dchi2_residual'][m]):15.2f} "
              f"{np.mean(d['dchi2_residual'][m] > 9):13.3f}")
    for nm, key in (("photon", "dchi2_photon"), ("residual", "dchi2_residual")):
        v = d[key]
        print(f"\nALL PAIRS, {nm} sigma: median {np.median(v):.2f}   "
              f"frac<1 {np.mean(v < 1):.3f}   frac 1-9 {np.mean((v >= 1) & (v <= 9)):.3f}"
              f"   frac>9 {np.mean(v > 9):.3f}")

    # --- the ceiling this implies ------------------------------------------
    # A source is recoverable if it is not blended, or if its blend carries a
    # 3-sigma splitting signature. This is an upper bound on completeness for
    # ANY method using this operator -- it assumes a perfect solver.
    full = np.load(a.out_dir / "blend_information.npz")
    rec = (full["is_blend"] == 0) | (full["dchi2_residual"] > 9)
    rec_ph = (full["is_blend"] == 0) | (full["dchi2_photon"] > 9)
    print(f"\nCOMPLETENESS CEILING -- fraction of truth sources a perfect solver "
          f"could recover\n{'mag':>8} {'n truth':>9} {'blend frac':>11} "
          f"{'ceiling (resid)':>16} {'ceiling (photon)':>17}")
    for lo, hi in zip(np.arange(-11, -5.9, 0.75), np.arange(-10.25, -5.15, 0.75)):
        m = (mag_all >= lo) & (mag_all < hi)
        if m.sum() < 3:
            continue
        print(f"{0.5*(lo+hi):+8.2f} {m.sum():9d} "
              f"{np.mean(full['is_blend'][m]):11.3f} "
              f"{np.mean(rec[m]):16.3f} {np.mean(rec_ph[m]):17.3f}")
    print(f"{'ALL':>8} {mag_all.size:9d} {np.mean(full['is_blend']):11.3f} "
          f"{np.mean(rec):16.3f} {np.mean(rec_ph):17.3f}")

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    for x, key, nm in ((ax[0], "dchi2_photon", "photon sigma (optimistic)"),
                       (ax[1], "dchi2_residual", "truth's own residual (real)")):
        s = x.scatter(d["sep"], np.maximum(d[key], 1e-3), c=mag, s=12,
                      alpha=.6, cmap="viridis")
        x.axhline(9, color="#e87ba4", lw=1.4, ls="--", label=r"$\Delta\chi^2=9$ (3$\sigma$)")
        x.axhline(1, color="0.4", lw=1, ls=":", label=r"$\Delta\chi^2=1$")
        x.set_yscale("log"); x.set_xlabel("pair separation (px)")
        x.set_ylabel(r"$\Delta\chi^2$ for merging the pair")
        x.set_title(nm); x.grid(color="0.9", lw=.6); x.legend(fontsize=8)
        plt.colorbar(s, ax=x, label="faint-member mag")
    ctr = 0.5 * (np.arange(-11, -5.9, 0.75) + np.arange(-10.25, -5.15, 0.75))
    nb = np.array([((mag_all >= c - .375) & (mag_all < c + .375)).sum() for c in ctr])
    def curve(mask):
        return np.array([mask[(mag_all >= c - .375) & (mag_all < c + .375)].mean()
                         if n >= 3 else np.nan for c, n in zip(ctr, nb)])
    ax[2].plot(ctr, curve(rec_ph), "-", color="0.45", lw=1.6,
               label="ceiling, photon sigma")
    ax[2].plot(ctr, curve(rec), "-", color="#2a78d6", lw=2.2,
               label="ceiling, truth's own residual")
    ax[2].fill_between(ctr, curve(rec), curve(rec_ph), color="0.85", zorder=0,
                       label="forward-model headroom")
    for c, spec in zip(("#e87ba4", "#eda100", "#008300"), a.matched):
        lab, _, path = spec.rpartition("=")
        mm = -2.5 * np.log10(np.maximum(np.load(path)["truth_box"], 1e-30))
        meas = np.array([((mm >= c2 - .375) & (mm < c2 + .375)).sum() / n
                         if n >= 3 else np.nan for c2, n in zip(ctr, nb)])
        ax[2].plot(ctr, meas, "o--", color=c, ms=5, lw=1.4, label=lab)
    ax[2].set_xlabel("truth magnitude  (fainter " + r"$\rightarrow$" + ")")
    ax[2].set_ylabel("completeness")
    ax[2].set_title("measured completeness vs the confusion ceiling")
    ax[2].grid(color="0.9", lw=.6); ax[2].legend(fontsize=8); ax[2].set_ylim(0, 1.05)
    fig.suptitle("Is the splitting information in the data?", fontsize=12)
    fig.tight_layout()
    fig.savefig(a.out_dir / "blend_information.png", dpi=140)
    print(f"\nwrote {a.out_dir}/blend_information.png")


if __name__ == "__main__":
    main()
