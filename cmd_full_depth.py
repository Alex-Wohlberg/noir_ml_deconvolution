#!/usr/bin/env python3
"""Full-range CMD + luminosity function, from an existing cmd_forced.py run.

WHY THIS EXISTS. cmd_two_band.plot_cmd sets its axes from
`np.percentile(allm, [1, 99])` over the POOLED catalogues. For most purposes
that is the right call -- it keeps the frame off a handful of outliers. But it
makes the figure structurally incapable of showing a DEPTH claim: the sources
that prove one catalogue reaches fainter than another are, by construction, in
the bottom percentile of the pooled distribution, so they are the first thing
clipped. On the m32 full-frame run it drops 34 of our stars and 8 of the
rival's below the drawn axis.

So the magnitude axis here spans the FULL data range. Colour is still clipped
for legibility -- a few hundred sources have wild colours because one band's
flux came out near zero -- but the number outside the frame is printed on the
panel rather than left implicit.

THE LUMINOSITY FUNCTION PANEL IS THE POINT. "Deeper" is not a statement about
where the faintest dot sits; a single spurious detection sets that. It is a
statement about counts per magnitude, and specifically about where each LF
TURNS OVER -- past the turnover a catalogue is incomplete, and excess counts
there are more likely fragmentation than recovery (CLAUDE.md 6.3).

Usage:
    python cmd_full_depth.py --run cmd_out_full_all --out cmd_depth_all.png
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="cmd_out_full_all")
ap.add_argument("--out", default=None)
ap.add_argument("--bin", type=float, default=0.25, help="LF bin width, mag")
ap.add_argument("--marker", type=float, default=2.0)
a = ap.parse_args()

run = Path(a.run)
out = Path(a.out or f"{run.name}_fullrange.png")
z = np.load(run / "cmd_catalogues.npz", allow_pickle=True)
meta = json.loads((run / "cmd_meta.json").read_text())

LAB = {"ours": "DECONVOLUTION\n(ADMM + conditional prior)",
       "rival": "REFERENCE DECONVOLUTION\n(l160 / l640)",
       "observed": "NO DECONVOLUTION\n(observed frames)"}
names = [n for n in ("ours", "rival", "observed") if f"{n}_m555" in z]

cat = {}
for n in names:
    m, c = z[f"{n}_m555"], z[f"{n}_colour"]
    ok = np.isfinite(m) & np.isfinite(c)
    cat[n] = (c[ok], m[ok])

# --- axes: magnitude FULL, colour clipped but counted ------------------------
allm = np.concatenate([m for _, m in cat.values()])
allc = np.concatenate([c for c, _ in cat.values()])
ylo, yhi = allm.min(), allm.max()
ypad = 0.03 * (yhi - ylo)
xlo, xhi = np.percentile(allc, [0.5, 99.5])
xpad = 0.10 * (xhi - xlo)

fig = plt.figure(figsize=(4.4 * len(names) + 5.0, 7.4))
gs = fig.add_gridspec(1, len(names) + 1, width_ratios=[1] * len(names) + [1.25],
                      wspace=0.08)
axes = [fig.add_subplot(gs[0, i]) for i in range(len(names))]

for ax, n in zip(axes, names):
    c, m = cat[n]
    ax.scatter(c, m, s=a.marker, c="k", alpha=0.35, linewidths=0, rasterized=True)
    ax.set_xlabel("F435W $-$ F555W")
    ax.set_xlim(xlo - xpad, xhi + xpad)
    ax.set_ylim(yhi + ypad, ylo - ypad)          # magnitudes: bright at top
    ax.tick_params(direction="in", top=True, right=True)
    ax.text(0.04, 0.985, LAB[n], transform=ax.transAxes, va="top", fontsize=10,
            linespacing=1.25)
    mad = 1.4826 * np.median(np.abs(c - np.median(c)))
    nout = int(((c < xlo - xpad) | (c > xhi + xpad)).sum())
    ax.text(0.04, 0.905,
            f"{len(m)} stars   colour MAD {mad:.3f}\n"
            f"faintest {m.max():.2f}   ({nout} outside colour range)",
            transform=ax.transAxes, va="top", fontsize=8, color="0.35",
            linespacing=1.4)
    # the faint limit, drawn, so the depth comparison is readable off the axis
    ax.axhline(m.max(), color="tab:red", lw=0.8, ls=":")
axes[0].set_ylabel("F555W  (instrumental STMAG)")
for ax in axes[1:]:
    ax.set_yticklabels([])

# --- luminosity function: the panel that actually adjudicates "deeper" -------
axl = fig.add_subplot(gs[0, len(names)])
bins = np.arange(np.floor(ylo * 4) / 4, np.ceil(yhi * 4) / 4 + a.bin, a.bin)
ctr = 0.5 * (bins[:-1] + bins[1:])
col = {"ours": "tab:blue", "rival": "tab:orange", "observed": "0.6"}
peak = {}
for n in names:
    h, _ = np.histogram(cat[n][1], bins)
    axl.step(h, ctr, where="mid", color=col[n], lw=1.6,
             label=f"{n}  (N={len(cat[n][1])})")
    peak[n] = ctr[h.argmax()]
    axl.plot(h.max(), peak[n], "o", color=col[n], ms=5)
axl.set_ylim(yhi + ypad, ylo - ypad)
axl.set_xlabel(f"stars per {a.bin:g} mag bin")
axl.set_xscale("log")
axl.tick_params(direction="in", top=True, right=True, labelleft=False)
axl.grid(alpha=0.25, lw=0.5)
axl.legend(loc="lower right", fontsize=8, framealpha=0.9)
# upper RIGHT: at the bright end the counts are low, so the curves hug the
# left of a log axis and the right is clear
axl.text(0.96, 0.985,
         "LUMINOSITY FUNCTION\ndots = LF peak; faintward\nof it a catalogue is\n"
         "incomplete, and excess\ncounts are as likely\nfragmentation as depth",
         transform=axl.transAxes, va="top", ha="right", fontsize=8.5,
         color="0.25", linespacing=1.35)

fig.suptitle(
    f"M32 / HST ACS-HRC  --  colour-magnitude diagram, FULL magnitude range"
    f"   ($\\Delta\\chi^2 \\geq {meta['min_dchi2']:g}$)", fontsize=11)
fig.text(0.5, 0.008,
         "Magnitude axis spans the complete data range -- no percentile "
         "clipping (the default figure cuts at the pooled 1-99%, which removes "
         "exactly the faintest sources).\n"
         "STMAG from PHOTFLAM/PHOTZPT, but the frames' EXPTIME is one exposure "
         "of a mosaic: the magnitude axis is INSTRUMENTAL (~4.4 mag offset) "
         "and stretched. Colour is the reliable axis.",
         ha="center", va="bottom", fontsize=7, color="0.4", linespacing=1.6)
fig.tight_layout(rect=(0, 0.035, 1, 0.955))
fig.savefig(out, dpi=180)
fig.savefig(out.with_suffix(".pdf"), dpi=180)
print(f"wrote {out} / {out.with_suffix('.pdf')}")

# --- the numbers the figure should be quoted with ---------------------------
print(f"\n{'':10s} {'N':>7s} {'LF peak':>8s} {'faintest':>9s} {'p99':>8s}")
for n in names:
    m = cat[n][1]
    print(f"{n:10s} {len(m):7d} {peak[n]:8.2f} {m.max():9.3f} "
          f"{np.percentile(m, 99):8.3f}")
if "ours" in cat and "rival" in cat:
    mo, mr = cat["ours"][1], cat["rival"][1]
    print(f"\n  limiting magnitude   ours {mo.max():.3f}  rival {mr.max():.3f}"
          f"   -> {mo.max() - mr.max():+.3f} mag")
    print(f"  LF peak              ours {peak['ours']:.2f}  rival "
          f"{peak['rival']:.2f}   -> {peak['ours'] - peak['rival']:+.2f} mag")
    faint = max(peak["ours"], peak["rival"])
    print(f"  counts FAINTWARD of the later LF peak ({faint:.2f}): "
          f"ours {int((mo > faint).sum())}  rival {int((mr > faint).sum())}"
          f"   ratio {(mo > faint).sum() / max((mr > faint).sum(), 1):.2f}")
    print("  ^ past the turnover BOTH catalogues are incomplete; an excess "
          "there is\n    as consistent with fragmentation as with recovery "
          "(CLAUDE.md 6.3).")
