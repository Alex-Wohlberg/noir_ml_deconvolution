"""Multiple zoom crops of the ef reconstructions, linear or asinh.

    python ef_zoom_gallery.py [--size 128] [--out ef_out/zooms_linear]
    python ef_zoom_gallery.py --stretch asinh --out ef_out/zooms_asinh

Writes one PNG per region, plus regions.csv recording where each came from so
a crop can be re-cut or quoted by coordinate rather than by eye.

Regions are chosen BY CONTENT, not by hand, so the set cannot be accused of
being picked to flatter a method: the two brightest, the two most crowded (by
l160's own peak count), the emptiest, and one deliberately straddling the 64px
tile boundaries at (256, 256) -- that last one is where a patchwise mosaic
would show seams and the global image should not.

EVERY PANEL IS IN l160 FLUX UNITS. The arms are affine-fitted onto l160 as
usual. The ef panel is fitted onto A*l160 -- l160 pushed through the SAME PSF --
because ef is a blurred measurement and comparing it to a deconvolution in raw
counts compares calibration, not structure. The fitted gain is 0.858, i.e. near
unity, which is the check that this mapping is not doing anything violent. Before
this, ef was displayed in its own arbitrary domain, fitted to nothing.

--stretch linear (default)
    Each of ef and l160 keeps its OWN vmax; the reconstruction columns share
    one. asinh compresses the bright end and makes l160's low-amplitude
    background mottle look as bright as real sources; linear separates them.

--stretch asinh
    ONE AsinhNorm for all five panels: same units, same linear_width, same
    vmax, so the mapping really is shared rather than five lookalike stretches.
    The width comes from the DATA (sig_std of the fitted ef panel, ~81), not
    from the arms (~0.3). That choice is the whole content of the figure, and
    it is not neutral:

      width from data  -- the arms' background renders pure black, because it
                          IS zero at the scale of the measurement noise. True
                          statement, and the bright ends still agree (p99.9
                          1.6k-9.8k across all panels) so sources stay visible.
      width from arms  -- ef and l160 saturate into a bright wash from noise
                          alone, since their backgrounds sit 300-600x above the
                          arms'. This is the failure mode that made an earlier
                          version of these figures draw l160 as a black/white
                          step at 420x too hard.

    BLACK IS NOT EMPTY. At width ~75, 88% (normless) to 94% (GroupNorm) of the
    pixels the solver actually put flux into fall below 0.1*width and render as
    black. They carry only 1.1-1.2% of the total flux, so the panels are honest
    about WHERE THE LIGHT IS -- but they are not a map of what the solver
    detected, and "the arms look clean" must not be read as "the arms are
    sparse". The exactly-zero fraction in each title is the quantity that
    actually supports the floor claim; the picture does not.

    The 590x background spread (0.27 for GLOBAL, 158 for l160) is real content,
    not miscalibration: ef and l160 carry detector noise and M32's diffuse
    light, the arms are point-source catalogues on a near-zero floor. No single
    asinh can render both faithfully, so the choice is declared rather than
    hidden, and vmin is pinned at 0 -- which clips ef's negative noise
    excursions, the price of keeping "black = exactly zero" readable.

DISPLAY RULE, and it was a real bug in an earlier version: the affine fit onto
l160 carries an OFFSET of ~+374 in this domain. It must be removed before
display or every exactly-zero pixel renders as mid-grey and the zero floor --
the whole finding -- becomes invisible.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm

import solver_metrics as sm
from red_pnp_deconvolve import TorchNorm, load_kernel, make_otf, sig_std
from compare_ef_all import load_arm, mosaic, affine_to, PSF

DATA = "m32_ef_v2_f555w"
ARMS = [("GroupNorm", "ef_out/v2_f555w"),
        ("normless (patchwise)", "ef_out/v2_f555w_normless")]
GLOBAL = Path("ef_out/global_normless/val_recon.npy")

# The regions are picked from l160's own peak counts, so which arms are drawn
# does not move the crops -- adding an arm adds a column, it does not change
# what is being looked at.


def clipped_median(a, iters=5, k=3.0):
    v = np.asarray(a, np.float64).ravel().copy()
    for _ in range(iters):
        m, s = np.median(v), np.std(v)
        keep = np.abs(v - m) < k * s
        if keep.sum() in (0, v.size):
            break
        v = v[keep]
    return float(np.median(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--out", type=Path, default=Path("ef_out/zooms_linear"))
    ap.add_argument("--hi-pct", type=float, default=99.7,
                    help="upper percentile for the vmax")
    ap.add_argument("--stretch", choices=["linear", "asinh"], default="linear")
    ap.add_argument("--width-from", choices=["data", "arms"], default="data",
                    help="asinh only: whose background sets linear_width. "
                         "See the module docstring -- 'arms' washes out ef and "
                         "l160, and is here so that claim can be checked.")
    ap.add_argument("--arm", action="append", default=None, metavar="LABEL=DIR",
                    help="repeatable; overrides the default arm set. DIR holds "
                         "val_recon.npy from a patchwise run on --data")
    ap.add_argument("--data", default=DATA,
                    help="patch dataset the arms were run on (for the mosaic "
                         "corners and the ef/l160 panels)")
    ap.add_argument("--global-recon", default=str(GLOBAL), metavar="PATH",
                    help="whole-frame recon to add as a final column; "
                         "'none' to omit")
    args = ap.parse_args()
    arms = ([tuple(s.rsplit("=", 1)) for s in args.arm] if args.arm else ARMS)
    global_recon = (None if args.global_recon.lower() == "none"
                    else Path(args.global_recon))
    args.out.mkdir(parents=True, exist_ok=True)

    obs0, ref0, _, meta0 = load_arm(arms[-1][1], args.data)
    ef_m, ref_m = mosaic(obs0, meta0), mosaic(ref0, meta0)

    # ef is a BLURRED measurement, so it is fitted onto l160 pushed through the
    # same PSF -- not onto l160 itself, which would ask a blurred image to match
    # a sharp one and absorb the difference into the gain.
    R, C = ef_m.shape
    Km = make_otf(load_kernel(PSF), (R, C), torch.device("cpu"))
    t = torch.from_numpy(np.ascontiguousarray(ref_m))[None, None].double()
    A_ref = torch.fft.irfft2(Km * torch.fft.rfft2(t), s=(R, C)).numpy()[0, 0]
    ef_fit, ef_g = affine_to(ef_m, A_ref)
    print(f"[units] ef -> A*l160 gain {ef_g:.3f} (near 1 = mapping is benign)")

    panels = [("ef (input)", ef_fit - clipped_median(ef_fit), "own"),
              ("l160 (rival)", ref_m - clipped_median(ref_m), "own")]
    for lab, d in arms:
        m, _ = affine_to(mosaic(np.load(Path(d) / "val_recon.npy")[:, 0], meta0),
                         ref_m)
        panels.append((lab, m - clipped_median(m), "arm"))
    if global_recon is not None and global_recon.exists():
        g = np.load(global_recon)
        g = g[0, 0] if g.ndim == 4 else g.squeeze()
        m, _ = affine_to(g, ref_m)
        panels.append(("normless (GLOBAL)", m - clipped_median(m), "arm"))

    S, H = args.size, ef_m.shape[0]

    # --- pick regions by content ------------------------------------------
    pk = sm.find_peaks(ref0)
    cnt = np.zeros((H // 64, H // 64))
    bright = np.zeros_like(cnt)
    for k, (yy, xx) in enumerate(meta0["corners"]):
        r, c = (yy - 768) // 64, (xx - 768) // 64
        cnt[r, c] = len(pk[k])
        bright[r, c] = ref0[k].max()

    def corner(r, c):
        return (int(np.clip(r * 64 + 32 - S // 2, 0, H - S)),
                int(np.clip(c * 64 + 32 - S // 2, 0, H - S)))

    regions = []
    for name, arr, rev in [("brightest", bright, True), ("crowded", cnt, True),
                           ("sparsest", cnt, False)]:
        flat = np.argsort(arr, axis=None)
        pick = flat[::-1] if rev else flat
        seen = 0
        for idx in pick:
            r, c = np.unravel_index(idx, arr.shape)
            y, x = corner(r, c)
            if any(abs(y - yy) < S // 2 and abs(x - xx) < S // 2
                   for _, yy, xx in regions):
                continue
            regions.append((f"{name}{seen+1}", y, x))
            seen += 1
            if seen == (2 if rev else 1):
                break
    # straddle the tile grid: a patchwise seam, if present, cuts this crop
    regions.append(("tileseam", 256 - S // 2, 256 - S // 2))

    # --- render ------------------------------------------------------------
    for name, y, x in regions:
        crops = [(lab, p[y:y + S, x:x + S], grp) for lab, p, grp in panels]
        arm_hi = max(np.percentile(c, args.hi_pct)
                     for lab, c, grp in crops if grp == "arm")
        if args.stretch == "asinh":
            # ONE norm for every panel: same units, same width, same vmax.
            src = crops[0][1] if args.width_from == "data" else \
                np.concatenate([c.ravel() for _, c, g in crops if g == "arm"])
            w = max(sig_std(src), 1e-30)
            hi_all = max(max(np.percentile(c, args.hi_pct) for _, c, _ in crops),
                         1e-30)
            shared = AsinhNorm(linear_width=w, vmin=0.0, vmax=hi_all)
        fig, axes = plt.subplots(1, len(crops),
                                 figsize=(2.7 * len(crops), 3.1))
        for ax, (lab, c, grp) in zip(axes, crops):
            if args.stretch == "asinh":
                ax.imshow(c, origin="lower", cmap="magma", norm=shared,
                          interpolation="nearest")
                own = ""
            else:
                hi = arm_hi if grp == "arm" else np.percentile(c, args.hi_pct)
                ax.imshow(c, origin="lower", cmap="magma", vmin=0.0,
                          vmax=max(hi, 1e-30), interpolation="nearest")
                own = "" if grp == "arm" else "  [own scale]"
            zt = "" if grp == "own" and lab.startswith("ef") \
                else f"\n{100*(c<=0).mean():.0f}% at floor"
            ax.set_title(lab + own + zt, fontsize=8)
            ax.axis("off")
        head = (f"ONE asinh for all panels (width {w:.3g} from the "
                f"{args.width_from}, vmax {hi_all:.3g}); the arms' background "
                f"is black because it is zero at that width"
                if args.stretch == "asinh" else
                "LINEAR.  Reconstruction columns share one scale; ef and l160 "
                "have their own")
        fig.suptitle(
            f"ef {name}  y={y}:{y+S} x={x}:{x+S}  — all panels in l160 flux "
            f"units (ef fitted via A*l160, gain {ef_g:.3f}), backgrounds "
            f"subtracted\n{head}.  l160 is a rival deconvolution, not a truth.",
            fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, 0.90))
        fig.savefig(args.out / f"zoom_{name}.png", dpi=140)
        plt.close(fig)

    with open(args.out / "regions.csv", "w") as f:
        f.write("name,y0,y1,x0,x1\n")
        for name, y, x in regions:
            f.write(f"{name},{y},{y+S},{x},{x+S}\n")
    print(f"wrote {len(regions)} {args.stretch} zooms ({S}px) to {args.out}/")
    for name, y, x in regions:
        print(f"  zoom_{name}.png   y={y}:{y+S}  x={x}:{x+S}")


if __name__ == "__main__":
    main()
