#!/usr/bin/env python3
"""
diag_fabrication.py

The reconstruction emits thousands of sources fainter than anything in the
truth (7182 of 10818 on m32_sim_f555w/64). --sparse-tau 2.0 is already on and
does not remove them. Before adding another prior-side penalty, ask the
question that killed the deblending constraint: CAN ANY STATISTIC SEPARATE
THEM FROM THE REAL FAINT SOURCES?

The natural statistic is the one the deblending test used, applied to a single
source against zero rather than to a pair. A candidate spike of flux f at
position p is supported by the measurement only if deleting it degrades the
fit:

    dchi2 = f^2 * sum(psf^2) / sigma_b^2

which is the matched-filter SNR^2 of that source in the OBSERVED frame. It uses
the observed noise, which is fixed, rather than the iterate's own background --
the thing --sparse-tau keys off, and which collapses as the solve sparsifies.

The whole ROC of the proposed cut can be read off an EXISTING reconstruction,
so this costs one pass, not a solver re-run. If spurious and real sources have
the same dchi2 distribution the cut cannot work and the honest fix is to
truncate the catalogue at the detection limit and report it.

Also reported: the flux at which a point source reaches 3 sigma in the observed
frame. Recon sources below it cannot be supported by the data at all,
independent of any solver choice.

Run:
    python diag_fabrication.py --recon m32sim_f555w_64/val_recon.npy \
        --data-dir /home/alex/noir_ml/global/ml-decon/data/m32_sim_f555w \
        --indices 0:64 --psf psf_m32sim_f555w.fits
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
from benchmark_eval import detect_and_measure, match_catalogues, sky_stats


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--recon", required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--psf", required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--indices", default="0:64")
    p.add_argument("--nsigma", type=float, default=3.0)
    p.add_argument("--edge", type=int, default=4)
    p.add_argument("--match-radius", type=float, default=1.0)
    p.add_argument("--out-dir", type=Path, default=Path("flux_cloud_diag"))
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    n = json.loads((a.data_dir / "norm.json").read_text())
    idx = parse_indices(a.indices, len(np.load(a.data_dir / f"{a.split}_ideal.npy")))
    ide = TorchNorm(n["ideal"]).inverse(torch.from_numpy(
        np.load(a.data_dir / f"{a.split}_ideal.npy")[idx]).to(torch.float64)).numpy()[:, 0]
    obs = TorchNorm(n["observed"]).inverse(torch.from_numpy(
        np.load(a.data_dir / f"{a.split}_observed.npy")[idx]).to(torch.float64)).numpy()[:, 0]
    arr = np.load(a.recon)
    rec = (arr[:, 0] if arr.ndim == 4 else arr)[:len(idx)]
    psf = np.asarray(load_kernel(a.psf), np.float64)
    psf = psf / psf.sum()
    npsf = float(np.sqrt(np.sum(psf ** 2)))   # matched-filter normalisation

    rows, lims = [], []
    for k in range(len(idx)):
        T, R, B = ide[k], rec[k], obs[k]
        sky_t, sig_t = sky_stats(T)
        sky_r, sig_r = sky_stats(R)
        _, sig_b = sky_stats(B)
        lims.append(a.nsigma * sig_b / npsf)          # 3-sigma point-source flux
        thr = sky_t + a.nsigma * sig_t                 # the TRUTH's absolute cut
        ns_r = (thr - sky_r) / max(sig_r, 1e-30)
        ip, ifx = detect_and_measure(T, a.nsigma, a.edge, 3)
        mp, mfx = detect_and_measure(R, ns_r, a.edge, 3)
        matched = {j for _, j in match_catalogues(ip, ifx, mp, mfx, a.match_radius)}
        for j in range(len(mp)):
            d = np.hypot(ip[:, 0] - mp[j][0], ip[:, 1] - mp[j][1])
            rows.append(dict(flux=float(mfx[j]), real=float(j in matched),
                             dchi2=float(mfx[j] ** 2 * npsf ** 2 / sig_b ** 2),
                             d_truth=float(d.min()) if len(ip) else np.inf))

    d = {key: np.array([r[key] for r in rows]) for key in rows[0]}
    real = d["real"] > 0
    mag = -2.5 * np.log10(np.maximum(d["flux"], 1e-30))
    np.savez(a.out_dir / "fabrication.npz", mag=mag, **d)
    lim = float(np.median(lims))

    print(f"\n{len(rows)} recon detections: {real.sum()} real, {(~real).sum()} "
          f"spurious ({100*(~real).mean():.1f}%)")
    print(f"3-sigma point-source flux limit in the OBSERVED frame: {lim:.1f} "
          f"= mag {-2.5*np.log10(lim):+.2f}")
    print(f"recon sources below that limit: {np.mean(d['flux'] < lim)*100:.1f}% "
          f"({np.sum(d['flux'] < lim)})  -- of which {100*np.mean(real[d['flux'] < lim]):.1f}% "
          f"are real")
    print(f"TRUTH sources below that limit would be undetectable by ANY method.\n")

    print(f"{'dchi2 (matched-filter SNR^2) distribution':<44}")
    for nm, m in (("real", real), ("spurious", ~real)):
        v = d["dchi2"][m]
        print(f"  {nm:9s} n={m.sum():6d}  median {np.median(v):10.2f}  "
              f"[16,84]% {np.percentile(v,16):8.2f} {np.percentile(v,84):10.2f}")

    # The ROC: what does cutting on dchi2 actually buy?
    print(f"\nCUT ON dchi2 -- the trade, read off this reconstruction directly")
    print(f"{'cut':>10} {'kept':>7} {'real kept':>10} {'purity':>8} "
          f"{'real lost':>10} {'spur removed':>13}")
    n_real = real.sum()
    for c in (0, 4, 9, 16, 25, 49, 100, 225, 400):
        keep = d["dchi2"] >= c
        if keep.sum() == 0:
            continue
        print(f"{c:10.0f} {keep.sum():7d} {(keep & real).sum():10d} "
              f"{100*real[keep].mean():7.1f}% "
              f"{100*(1-(keep & real).sum()/n_real):9.1f}% "
              f"{100*(1-(keep & ~real).sum()/max((~real).sum(),1)):12.1f}%")

    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))
    bins = np.logspace(-3, 6, 60)
    for nm, m, c in (("real (matched to truth)", real, "#2a78d6"),
                     ("spurious", ~real, "#e87ba4")):
        ax[0].hist(np.clip(d["dchi2"][m], 1e-3, None), bins=bins, alpha=.6,
                   color=c, label=nm)
    ax[0].axvline(9, color="0.3", ls="--", lw=1.4, label=r"$\Delta\chi^2=9$")
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlabel(r"$\Delta\chi^2$ of the source against zero")
    ax[0].set_ylabel("count"); ax[0].legend(fontsize=8)
    ax[0].set_title("can the statistic separate them?")
    ax[0].grid(color="0.9", lw=.6)

    ctr = np.arange(-11, -1.9, 0.5)
    fr = [np.mean(real[(mag >= c - .25) & (mag < c + .25)])
          if ((mag >= c - .25) & (mag < c + .25)).sum() >= 5 else np.nan for c in ctr]
    ax[1].plot(ctr, fr, "o-", color="#008300", ms=5)
    ax[1].axvline(-2.5 * np.log10(lim), color="#e87ba4", ls="--", lw=1.5,
                  label=f"3$\\sigma$ limit, mag {-2.5*np.log10(lim):+.2f}")
    ax[1].set_xlabel("recon magnitude  (fainter " + r"$\rightarrow$" + ")")
    ax[1].set_ylabel("fraction real (purity)")
    ax[1].set_title("purity vs magnitude"); ax[1].legend(fontsize=8)
    ax[1].grid(color="0.9", lw=.6); ax[1].set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(a.out_dir / "fabrication.png", dpi=140)
    print(f"\nwrote {a.out_dir}/fabrication.png")


if __name__ == "__main__":
    main()
