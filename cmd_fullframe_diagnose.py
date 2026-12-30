#!/usr/bin/env python3
"""Where does the full-frame CMD gain, and where does it still lose?

Takes the cmd_forced.py catalogues for the two solver arms plus the shared
rival deconvolution and answers three questions the summary MAD cannot:

  1. DEPTH   -- luminosity function per arm. More stars is only a win if they
                are at the faint end rather than fragments of bright ones.
  2. WHERE   -- colour scatter binned in F555W, on the stars EVERY panel found.
                A pooled MAD hides whether the excess is a faint-end noise
                problem (fixable with the cut) or a bright-end systematic
                (fixable only in the solver).
  3. WHICH BAND -- per-band magnitude residual against the rival at matched
                positions. Colour error is m435 - m555, so it has to come from
                one of them; a colour-only view cannot say which, and the two
                have different fixes.

Cross-matching to the rival is 1 px, the same radius the rest of the suite
uses. Note this is matching two CATALOGUES, not measuring against a truth --
the rival (l160/l640) is itself a deconvolution, so every "residual" below is
a DISAGREEMENT, not an error. Which of the two is closer to the sky is not
decidable from these data.

Usage:
  python cmd_fullframe_diagnose.py --joint DIR --matched DIR --out-dir DIR
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument("--joint", type=Path, required=True)
ap.add_argument("--matched", type=Path, required=True)
ap.add_argument("--out-dir", type=Path, required=True)
ap.add_argument("--match-radius", type=float, default=1.0)
a = ap.parse_args()
a.out_dir.mkdir(parents=True, exist_ok=True)

C = {}
for name, p in (("joint", a.joint), ("matched", a.matched)):
    d = np.load(p / "cmd_catalogues.npz")
    C[name] = {k[5:]: d[k] for k in d if k.startswith("ours_")}
    C["rival"] = {k[6:]: d[k] for k in d if k.startswith("rival_")}


def nmad(v):
    v = v[np.isfinite(v)]
    return float(1.4826 * np.median(np.abs(v - np.median(v)))) if len(v) else np.nan


def xmatch(src, dst, r):
    """index into dst for each src row, -1 where unmatched"""
    t = cKDTree(np.column_stack([dst["x"], dst["y"]]))
    dd, ii = t.query(np.column_stack([src["x"], src["y"]]), k=1,
                     distance_upper_bound=r * (1 + 1e-9))
    ok = np.isfinite(dd) & (dd <= r)
    ii = np.where(ok, ii, -1)
    return ii


ARMS = ("joint", "matched")
M = {n: xmatch(C[n], C["rival"], a.match_radius) for n in ARMS}

# ---- the stars every panel found, so the arms are ranked on one sample ------
common_r = None
for n in ARMS:
    s = set(M[n][M[n] >= 0].tolist())
    common_r = s if common_r is None else (common_r & s)
common_r = np.array(sorted(common_r))

print("=" * 78)
print("FULL-FRAME CMD -- 2048^2, dchi2 >= 470, forced photometry on an S/N stack")
print("=" * 78)
print(f"  rival (l160/l640) catalogue: {len(C['rival']['m555'])} stars")
print(f"  stars recovered by BOTH arms and present in the rival: {len(common_r)}")
print()
print(f"  {'arm':<9s} {'stars':>7s} {'vs rival':>9s} {'matched':>8s} {'unmatched':>10s} "
      f"{'colour MAD':>11s} {'clump colour':>13s}")
for n in ARMS + ("rival",):
    c = C[n]
    if n == "rival":
        print(f"  {'rival':<9s} {len(c['m555']):7d} {1.0:9.2f} {'-':>8s} {'-':>10s} "
              f"{nmad(c['colour']):11.3f} {'-':>13s}")
        continue
    nm = int((M[n] >= 0).sum())
    print(f"  {n:<9s} {len(c['m555']):7d} {len(c['m555'])/len(C['rival']['m555']):9.2f} "
          f"{nm:8d} {len(c['m555'])-nm:10d} {nmad(c['colour']):11.3f}", end="")
    # clump offset on the common sample
    sel = np.isin(M[n], common_r)
    print(f" {np.median(c['colour'][sel]) - np.median(C['rival']['colour'][common_r]):+13.3f}")

# ---- 1. luminosity function ------------------------------------------------
lo, hi = 17.0, 26.0
bins = np.arange(lo, hi + 0.25, 0.25)
mid = 0.5 * (bins[1:] + bins[:-1])
LF = {n: np.histogram(C[n]["m555"], bins=bins)[0] for n in ARMS + ("rival",)}

print("\n  --- luminosity function, F555W (0.25 mag bins) ---")
print(f"  {'mag':>6s} {'joint':>7s} {'matched':>8s} {'rival':>7s} {'j/rival':>8s}")
for i in range(0, len(mid), 4):
    r = LF["rival"][i]
    print(f"  {mid[i]:6.2f} {LF['joint'][i]:7d} {LF['matched'][i]:8d} {r:7d} "
          f"{(LF['joint'][i]/r if r else np.nan):8.2f}")
peak = {n: mid[int(np.argmax(LF[n]))] for n in LF}
print(f"  LF turnover: joint {peak['joint']:.2f}  matched {peak['matched']:.2f}  "
      f"rival {peak['rival']:.2f}   (turnover = where incompleteness takes over)")

# ---- 2. colour scatter vs magnitude, on the common sample ------------------
mb = np.arange(18.0, 25.01, 0.5)
print("\n  --- colour DISAGREEMENT with the rival vs F555W (common stars) ---")
print(f"  {'F555W':>12s} {'N':>6s} {'joint':>8s} {'matched':>8s}")
prof = {n: [] for n in ARMS}
prof_n = []
for i in range(len(mb) - 1):
    m0, m1 = mb[i], mb[i + 1]
    sel_r = common_r[(C["rival"]["m555"][common_r] >= m0) &
                     (C["rival"]["m555"][common_r] < m1)]
    prof_n.append(len(sel_r))
    row = []
    for n in ARMS:
        idx = np.where(np.isin(M[n], sel_r))[0]
        j = M[n][idx]
        row.append(nmad(C[n]["colour"][idx] - C["rival"]["colour"][j]) if len(idx) > 20 else np.nan)
        prof[n].append(row[-1])
    print(f"  {m0:5.1f}-{m1:4.1f} {len(sel_r):6d} {row[0]:8.3f} {row[1]:8.3f}")

# ---- 3. which band carries it ---------------------------------------------
print("\n  --- per-band DISAGREEMENT with the rival (common stars) ---")
print(f"  {'arm':<9s} {'d m435 med':>11s} {'MAD':>7s} {'d m555 med':>11s} {'MAD':>7s}")
band_stats = {}
for n in ARMS:
    idx = np.where(np.isin(M[n], common_r))[0]
    j = M[n][idx]
    d435 = C[n]["m435"][idx] - C["rival"]["m435"][j]
    d555 = C[n]["m555"][idx] - C["rival"]["m555"][j]
    band_stats[n] = dict(d435=d435, d555=d555)
    print(f"  {n:<9s} {np.median(d435):+11.3f} {nmad(d435):7.3f} "
          f"{np.median(d555):+11.3f} {nmad(d555):7.3f}")

# ---- 4. is the systematic flat (a zero point) or sloped (a distortion)? -----
# A CONSTANT offset is calibratable and harmless to the science; a magnitude-
# dependent one shears the sequences and cannot be removed with a zero point.
# The pooled median cannot tell them apart, which is why this is measured.
mb2 = np.arange(19.0, 22.51, 0.5)
slope = {n: {"m": [], "d435": [], "d555": [], "dc": []} for n in ARMS}
for n in ARMS:
    idx = np.where(np.isin(M[n], common_r))[0]
    j = M[n][idx]
    for m0 in mb2[:-1]:
        s = (C["rival"]["m555"][j] >= m0) & (C["rival"]["m555"][j] < m0 + 0.5)
        if s.sum() < 30:
            continue
        p = float(np.median(C[n]["m435"][idx][s] - C["rival"]["m435"][j][s]))
        q = float(np.median(C[n]["m555"][idx][s] - C["rival"]["m555"][j][s]))
        slope[n]["m"].append(m0 + 0.25)
        slope[n]["d435"].append(p); slope[n]["d555"].append(q)
        slope[n]["dc"].append(p - q)
print("\n  --- colour systematic: drift across the magnitude range ---")
for n in ARMS:
    dc = np.array(slope[n]["dc"])
    print(f"  {n:<9s} {dc[0]:+.3f} at {slope[n]['m'][0]:.2f}  ->  "
          f"{dc[-1]:+.3f} at {slope[n]['m'][-1]:.2f}   drift {abs(dc[-1]-dc[0]):.3f} mag")

# ---- 5. are the extra sources fragments? -----------------------------------
# Fragments sit on top of their parent. A merely DENSER catalogue has its
# nearest-neighbour distance shrink as 1/sqrt(N) and nothing else. This
# separates "we split bright stars" from "we detect more stars", which the
# luminosity function alone cannot do and which is CLAUDE.md's largest open
# discrepancy with the reference catalogue.
def nn_median(c):
    p = np.column_stack([c["x"], c["y"]])
    return cKDTree(p).query(p, k=2)[0][:, 1]
NN = {n: nn_median(C[n]) for n in ARMS + ("rival",)}
base, nr = float(np.median(NN["rival"])), len(C["rival"]["m555"])
print("\n  --- fragmentation test: nearest-neighbour vs the 1/sqrt(N) expectation ---")
print(f"  {'cat':<9s} {'N':>6s} {'NN med':>7s} {'expect':>7s} {'ratio':>6s} {'<3px':>7s}")
for n in ("rival",) + ARMS:
    N = len(C[n]["m555"])
    exp = base * np.sqrt(nr / N)
    print(f"  {n:<9s} {N:6d} {np.median(NN[n]):7.2f} {exp:7.2f} "
          f"{np.median(NN[n])/exp:6.2f} {100*np.mean(NN[n]<3):6.1f}%")
print("  ratio ~1 = extra sources distributed like an independent population.")
print("  NOTE this rules out SPLITTING, not fabrication -- spurious noise peaks")
print("  would also be unclustered. Purity needs a truth, which this field lacks.")

# ============================ FIGURE ========================================
COL = {"joint": "#d1495b", "matched": "#3c6e97", "rival": "#6c757d"}
fig = plt.figure(figsize=(15, 14))
gs = fig.add_gridspec(3, 3, hspace=0.38, wspace=0.28)

# (a-c) the three CMDs, identical axes
lim_c, lim_m = (-0.8, 2.4), (25.8, 17.2)
for k, n in enumerate(("joint", "matched", "rival")):
    ax = fig.add_subplot(gs[0, k])
    ax.hexbin(C[n]["colour"], C[n]["m555"], gridsize=(70, 90),
              extent=(*lim_c, lim_m[1], lim_m[0]), cmap="magma_r",
              bins="log", mincnt=1, linewidths=0)
    ax.set_xlim(*lim_c); ax.set_ylim(*lim_m)
    ax.set_xlabel("F435W $-$ F555W")
    if k == 0:
        ax.set_ylabel("F555W (STMAG)")
    ttl = {"joint": "joint 2-band prior, $t_{max}$=188",
           "matched": "matched 1-band priors, $t_{max}$=75",
           "rival": "rival deconvolution (l160/l640)"}[n]
    ax.set_title(f"{ttl}\n{len(C[n]['m555'])} stars   colour MAD "
                 f"{nmad(C[n]['colour']):.3f}", fontsize=10)
    ax.grid(alpha=0.15)

# (d) luminosity function
ax = fig.add_subplot(gs[1, 0])
for n in ARMS + ("rival",):
    ax.step(mid, LF[n], where="mid", color=COL[n], lw=1.8,
            label=f"{n} ({len(C[n]['m555'])})")
ax.set_yscale("log")
ax.set_xlabel("F555W (STMAG)"); ax.set_ylabel("stars per 0.25 mag")
ax.set_title("luminosity function", fontsize=10)
ax.legend(fontsize=8, frameon=False); ax.grid(alpha=0.15)

# (e) colour disagreement vs magnitude
ax = fig.add_subplot(gs[1, 1])
mmid = 0.5 * (mb[1:] + mb[:-1])
for n in ARMS:
    ax.plot(mmid, prof[n], "o-", color=COL[n], lw=1.8, ms=4, label=n)
ax.axhline(0, color="k", lw=0.6)
ax.set_xlabel("F555W (STMAG)")
ax.set_ylabel(r"colour disagreement, NMAD")
ax.set_title("where the colour error lives\n(common stars, vs rival)", fontsize=10)
ax.legend(fontsize=8, frameon=False); ax.grid(alpha=0.15)

# (f) per-band residual distributions
ax = fig.add_subplot(gs[1, 2])
bb = np.linspace(-1.5, 1.5, 80)
for n in ARMS:
    ax.hist(band_stats[n]["d435"], bins=bb, histtype="step", lw=1.8,
            color=COL[n], label=f"{n}  $\\Delta$F435W")
    ax.hist(band_stats[n]["d555"], bins=bb, histtype="step", lw=1.2, ls="--",
            color=COL[n], label=f"{n}  $\\Delta$F555W")
ax.axvline(0, color="k", lw=0.6)
ax.set_xlabel("ours $-$ rival (mag)"); ax.set_ylabel("stars")
ax.set_title("which band carries the disagreement", fontsize=10)
ax.legend(fontsize=7, frameon=False); ax.grid(alpha=0.15)

# (g) the systematic: flat (calibratable) or sloped (a distortion)?
ax = fig.add_subplot(gs[2, 0])
for n in ARMS:
    ax.plot(slope[n]["m"], slope[n]["dc"], "o-", color=COL[n], lw=1.8, ms=4,
            label=f"{n}  (drift "
                  f"{abs(slope[n]['dc'][-1]-slope[n]['dc'][0]):.3f})")
ax.axhline(0, color="k", lw=0.6)
ax.set_xlabel("F555W (STMAG)"); ax.set_ylabel(r"$\Delta$(F435W$-$F555W) vs rival")
ax.set_title("is the colour offset a ZERO POINT or a TILT?\n"
             "flat = calibratable, sloped = shears the CMD", fontsize=10)
ax.legend(fontsize=8, frameon=False); ax.grid(alpha=0.15)

# (h) per band, vs magnitude
ax = fig.add_subplot(gs[2, 1])
for n in ARMS:
    ax.plot(slope[n]["m"], slope[n]["d435"], "o-", color=COL[n], lw=1.8, ms=4,
            label=f"{n} F435W")
    ax.plot(slope[n]["m"], slope[n]["d555"], "s--", color=COL[n], lw=1.2, ms=3,
            alpha=0.7, label=f"{n} F555W")
ax.axhline(0, color="k", lw=0.6)
ax.set_xlabel("F555W (STMAG)"); ax.set_ylabel("ours $-$ rival (mag)")
ax.set_title("per-band offset vs magnitude", fontsize=10)
ax.legend(fontsize=7, frameon=False); ax.grid(alpha=0.15)

# (i) fragmentation test
ax = fig.add_subplot(gs[2, 2])
nb2 = np.linspace(0, 40, 80)
for n in ("rival",) + ARMS:
    ax.hist(NN[n], bins=nb2, histtype="step", lw=1.8, color=COL[n], density=True,
            label=f"{n}  med {np.median(NN[n]):.1f} px")
for n in ARMS:
    ax.axvline(base * np.sqrt(nr / len(C[n]["m555"])), color=COL[n], ls=":", lw=1.2)
ax.set_xlabel("nearest-neighbour distance (px)")
ax.set_ylabel("density")
ax.set_title("fragmentation test\n(dotted = 1/$\\sqrt{N}$ expectation)", fontsize=10)
ax.legend(fontsize=8, frameon=False); ax.grid(alpha=0.15)

fig.suptitle("M32 full frame (2048$^2$) -- two-band CMD, forced photometry, "
             r"$\Delta\chi^2 \geq 470$", fontsize=13)
fig.savefig(a.out_dir / "cmd_fullframe_diagnose.png", dpi=140,
            bbox_inches="tight")
print(f"\nwrote {a.out_dir}/cmd_fullframe_diagnose.png")

(a.out_dir / "summary.json").write_text(json.dumps({
    "n_stars": {n: int(len(C[n]["m555"])) for n in ARMS + ("rival",)},
    "colour_mad": {n: nmad(C[n]["colour"]) for n in ARMS + ("rival",)},
    "n_common_rival": int(len(common_r)),
    "lf_turnover": {n: float(peak[n]) for n in peak},
    "band_residual": {n: {"d435_med": float(np.median(band_stats[n]["d435"])),
                          "d435_mad": nmad(band_stats[n]["d435"]),
                          "d555_med": float(np.median(band_stats[n]["d555"])),
                          "d555_mad": nmad(band_stats[n]["d555"])} for n in ARMS},
}, indent=2))
