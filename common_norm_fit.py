#!/usr/bin/env python3
"""Fit ONE asinh map for both bands, choose beta by measuring its cost, and verify.

Step 1 of the two-band plan. The per-band map divides out the colour (a measured
3.86x flux ratio reaches the networks as 0.87x in z), so a two-band prior needs a
single flux -> z map: same median CONVENTION, same beta, same span.

beta is not free. Pinning a common beta moves both bands' targets in z, and
CLAUDE.md 3 records what happens when a target's std falls too far against the
unit-variance diffusion noise: "predict blank" becomes loss-optimal and the prior
collapses. So beta is chosen here by sweeping it and reading off the target std,
not by picking a round number.

MEDIAN CONVENTION. The ideal channel is 0 in both bands, nothing to decide. The
observed channel's median is the SKY, which genuinely differs (207 vs 386
counts), so it stays per-band -- z then depends on (x - sky), and a source of
given amplitude above its own sky maps to the same z in both bands. That is the
invariance that matters for photometry; a common median would instead encode the
sky difference as a colour.
"""
import json

import numpy as np
import torch

from red_pnp_deconvolve import TorchNorm

ML = "/home/alex/noir_ml/global/ml-decon"
D = {"F435W": f"{ML}/data/m32_sim_f435w_p128",
     "F555W": f"{ML}/data/m32_sim_f555w_p128"}
NP = 256
QS = [50, 90, 99, 99.9]

# BULK stats (std, percentiles) come from a subsample -- NP patches is 4 Mpx,
# far more than those need. EXTREMES DO NOT. lo_s/hi_s are set by min and max,
# and a subsample's max is not the field's max: fitting hi_s from 256 patches
# put 0.0005% of F555W's ideal and 0.0048% of its observed pixels outside [0,1],
# which the span guard in core/normalize.py caught at generation time. Extremes
# are therefore streamed exactly over the FULL train split, chunked to stay
# inside memory.
CHUNK = 256


def exact_range(path, norm):
    """(min, max) in physical flux over the whole array, without loading it."""
    z = np.load(path, mmap_mode="r")
    tn, lo, hi = TorchNorm(norm), np.inf, -np.inf
    for s in range(0, len(z), CHUNK):
        x = tn.inverse(torch.from_numpy(np.asarray(z[s:s + CHUNK, 0]))).numpy()
        lo, hi = min(lo, float(x.min())), max(hi, float(x.max()))
    return lo, hi


raw, old, rng_ = {}, {}, {}
for band, d in D.items():
    n = json.load(open(f"{d}/norm.json"))
    old[band] = n
    raw[band], rng_[band] = {}, {}
    for ch in ("observed", "ideal"):
        z = np.load(f"{d}/train_{ch}.npy", mmap_mode="r")[:NP, 0]
        raw[band][ch] = TorchNorm(n[ch]).inverse(torch.from_numpy(np.asarray(z))).numpy()
        rng_[band][ch] = exact_range(f"{d}/train_{ch}.npy", n[ch])
        print(f"[range] {band} {ch}: exact train min/max "
              f"{rng_[band][ch][0]:.4g} / {rng_[band][ch][1]:.4g}   "
              f"(the {NP}-patch subsample would have said "
              f"{raw[band][ch].min():.4g} / {raw[band][ch].max():.4g})")


def zmap(x, median, beta, lo_s, hi_s):
    return (np.arcsinh((x - median) / beta) - lo_s) / (hi_s - lo_s)


W = 78
print("=" * W)
print("CHOOSING beta -- the cost is the TARGET STD IN Z (CLAUDE.md 3)")
print("=" * W)
print("  A common beta moves both bands. Too large and the target shrinks against")
print("  the unit diffusion noise until 'predict blank' wins; too small and the")
print("  span stretches to cover the bright end, which does the same thing.")
print(f"\n  current per-band fits: beta {old['F435W']['ideal']['beta']:.1f} (B) / "
      f"{old['F555W']['ideal']['beta']:.1f} (V), target std "
      f"{raw['F435W']['ideal'].std():.4f} / {raw['F555W']['ideal'].std():.4f} in flux")

ideal_max = max(rng_[b]["ideal"][1] for b in D)
nz = np.concatenate([raw[b]["ideal"][raw[b]["ideal"] > 0] for b in D])
print(f"\n  {'beta':>8s} {'hi_s':>8s} {'std B':>9s} {'std V':>9s} "
      f"{'z p99 B':>9s} {'z p99 V':>9s} {'range used':>11s}")
#
# SELECTION RULE, stated before looking: target std is monotone DECREASING in
# beta (smaller beta -> more of the faint population sits near the linear knee),
# so "maximise std" would just walk to the bottom of whatever grid is written
# down. It is not a criterion. The real constraint on a SPARSE channel is the
# faint end: beta is the flux at which the map stops being linear, so it should
# sit at or below the faintest source the data can support, and the grid must be
# wide enough that the choice is interior rather than an edge.
#
# The detection limit is the anchor. Median detectability is ~0.5 sigma and the
# 3-sigma cut sits at the 88th percentile of the rendered population
# (band_traindata_probe.py), so take beta = the ideal flux of a source at that
# cut, in the FAINTER band -- below it the map is linear and faint sources stay
# resolved, above it they compress.
det_cut = float(np.percentile(raw["F435W"]["ideal"][raw["F435W"]["ideal"] > 0], 88))
best = None
for beta in (40., 60., 80., 100., 150., 200., 247.3, 300., 400., 509.95,
             700., 945.5, 1200., 1800.):
    hi = float(np.arcsinh(ideal_max / beta))
    sb = zmap(raw["F435W"]["ideal"], 0.0, beta, 0.0, hi)
    sv = zmap(raw["F555W"]["ideal"], 0.0, beta, 0.0, hi)
    p99b = np.percentile(sb[sb > 0], 99)
    p99v = np.percentile(sv[sv > 0], 99)
    used = max(sb.max(), sv.max()) - min(sb.min(), sv.min())
    keep = sb.std() >= 0.045 and sv.std() >= 0.045
    if keep and (best is None or abs(beta - det_cut) < abs(best[0] - det_cut)):
        best = (beta, sb.std(), hi)
    print(f"  {beta:8.1f} {hi:8.4f} {sb.std():9.4f} {sv.std():9.4f} "
          f"{p99b:9.4f} {p99v:9.4f} {used:11.4f}"
          f"{'' if keep else '   std too low'}")

if best is None:
    raise SystemExit("\nNo candidate keeps both bands' target std at the working "
                     "level -- the common map costs more than it buys. STOP and "
                     "report this rather than picking one anyway.")
BETA_I, _, HI_I = best
print(f"\n  F435W 3-sigma detection cut sits at ideal flux {det_cut:.1f}"
      f"  -> nearest admissible beta {BETA_I:.1f}")
print(f"\n  chosen ideal beta = {BETA_I:.4f}, hi_s = {HI_I:.6f}, lo_s = 0.0")

# ---- observed channel: same beta logic, median stays per band ---------------
med = {b: float(np.median(raw[b]["observed"])) for b in D}
amp_lo = min(rng_[b]["observed"][0] - med[b] for b in D)
amp_hi = max(rng_[b]["observed"][1] - med[b] for b in D)
BETA_O = float(np.sqrt(old["F435W"]["observed"]["beta"] * old["F555W"]["observed"]["beta"]))
LO_O = float(np.arcsinh(amp_lo / BETA_O))
HI_O = float(np.arcsinh(amp_hi / BETA_O))
print(f"  chosen observed beta = {BETA_O:.4f} (geometric mean of the two sky sigmas, "
      f"{old['F435W']['observed']['beta']:.1f} and {old['F555W']['observed']['beta']:.1f})")
print(f"                 lo_s = {LO_O:.6f}  hi_s = {HI_O:.6f}")

NEW = {b: {"ideal": {"method": "asinh", "median": 0.0, "beta": BETA_I,
                     "lo_s": 0.0, "hi_s": HI_I},
           "observed": {"method": "asinh",
                        "median": float(np.median(raw[b]["observed"])),
                        "beta": BETA_O, "lo_s": LO_O, "hi_s": HI_O}}
       for b in D}

# ---- VERIFICATION ----------------------------------------------------------
print("\n" + "=" * W)
print("VERIFICATION -- what this does and does NOT establish")
print("=" * W)
ok = True


def check(name, passed, detail=""):
    global ok
    ok &= bool(passed)
    print(f"  [{'PASS' if passed else 'FAIL'}] {name}{'  ' + detail if detail else ''}")


# V1 round trip
errs = []
for b in D:
    for ch in ("observed", "ideal"):
        n = TorchNorm(NEW[b][ch])
        x = torch.from_numpy(raw[b][ch].astype(np.float64))
        errs.append(float((n.inverse(n.forward(x)) - x).abs().max()
                          / max(float(x.abs().max()), 1e-30)))
check("round-trip exact", max(errs) < 1e-12, f"max rel err {max(errs):.2e}")

# V2 band independence: the SAME flux must give the SAME z (ideal channel)
probe = torch.tensor([100., 1e3, 1e4, 1e5], dtype=torch.float64)
zb = TorchNorm(NEW["F435W"]["ideal"]).forward(probe)
zv = TorchNorm(NEW["F555W"]["ideal"]).forward(probe)
check("ideal map is band-independent", bool(torch.equal(zb, zv)),
      "identical flux -> identical z, bit for bit")

za = TorchNorm(NEW["F435W"]["observed"]).forward(probe + NEW["F435W"]["observed"]["median"])
zc = TorchNorm(NEW["F555W"]["observed"]).forward(probe + NEW["F555W"]["observed"]["median"])
check("observed map is band-independent above each sky", bool(torch.equal(za, zc)),
      "same amplitude over own sky -> same z")

# V3 in range
fr = {b: float(np.mean((TorchNorm(NEW[b]["ideal"]).forward(
    torch.from_numpy(raw[b]["ideal"].astype(np.float64))).numpy() > 1.0))) for b in D}
check("no ideal pixels encode above z = 1", max(fr.values()) == 0.0,
      f"B {fr['F435W']:.4%}  V {fr['F555W']:.4%}")

# V4 the claim that motivated all of this
print()
fB = np.percentile(raw["F435W"]["ideal"][raw["F435W"]["ideal"] > 0], QS)
fV = np.percentile(raw["F555W"]["ideal"][raw["F555W"]["ideal"] > 0], QS)
oB = np.array([float(TorchNorm(old["F435W"]["ideal"]).forward(torch.tensor(f))) for f in fB])
oV = np.array([float(TorchNorm(old["F555W"]["ideal"]).forward(torch.tensor(f))) for f in fV])
nB = np.array([float(TorchNorm(NEW["F435W"]["ideal"]).forward(torch.tensor(f))) for f in fB])
nV = np.array([float(TorchNorm(NEW["F555W"]["ideal"]).forward(torch.tensor(f))) for f in fV])
print(f"  {'':16s}" + "".join(f"{'p%g' % q:>11s}" for q in QS))
print(f"  {'V/B in flux':16s}" + "".join(f"{v:11.2f}" for v in fV / fB))
print(f"  {'V/B in z, OLD':16s}" + "".join(f"{v:11.2f}" for v in oV / oB))
print(f"  {'V/B in z, NEW':16s}" + "".join(f"{v:11.2f}" for v in nV / nB))
mono = bool(np.all((fV > fB) == (nV > nB)))
check("colour survives into z", mono and np.all(nV / nB > 1.0),
      "z ordering now follows flux ordering in every percentile")

# V5 the cost
print()
print(f"  target std in z   OLD  B {raw['F435W']['ideal'].std() * 0 + np.std(TorchNorm(old['F435W']['ideal']).forward(torch.from_numpy(raw['F435W']['ideal'].astype(np.float64))).numpy()):.4f}"
      f"   V {np.std(TorchNorm(old['F555W']['ideal']).forward(torch.from_numpy(raw['F555W']['ideal'].astype(np.float64))).numpy()):.4f}")
sB = float(np.std(TorchNorm(NEW['F435W']['ideal']).forward(torch.from_numpy(raw['F435W']['ideal'].astype(np.float64))).numpy()))
sV = float(np.std(TorchNorm(NEW['F555W']['ideal']).forward(torch.from_numpy(raw['F555W']['ideal'].astype(np.float64))).numpy()))
print(f"  target std in z   NEW  B {sB:.4f}   V {sV:.4f}")
check("neither band's target shrinks below today's working level",
      min(sB, sV) >= 0.045, "0.0453 is what the trained f555w checkpoint uses")

# V6 the actual bug: was B's conditioning outside the V prior's trained range,
#    and is it inside the JOINT range now? This is the OOD claim, not arithmetic.
print()
oldB = np.load(f"{D['F435W']}/train_observed.npy", mmap_mode="r")[:NP, 0]
oldV = np.load(f"{D['F555W']}/train_observed.npy", mmap_mode="r")[:NP, 0]
newB = TorchNorm(NEW["F435W"]["observed"]).forward(
    torch.from_numpy(raw["F435W"]["observed"].astype(np.float64))).numpy()
newV = TorchNorm(NEW["F555W"]["observed"]).forward(
    torch.from_numpy(raw["F555W"]["observed"].astype(np.float64))).numpy()
oldV_p1, oldV_p99 = np.percentile(oldV, [1, 99])
print(f"  OLD  F555W prior's trained observed z spans p1 {oldV_p1:.4f} .. "
      f"p99 {oldV_p99:.4f}")
print(f"       F435W data re-encoded into it has median "
      f"{float(np.median(TorchNorm(old['F555W']['observed']).forward(torch.from_numpy(raw['F435W']['observed'].astype(np.float64))).numpy())):.4f}")
joint = np.concatenate([newB.ravel(), newV.ravel()])
jp1, jp99 = np.percentile(joint, [1, 99])
print(f"  NEW  joint trained observed z spans p1 {jp1:.4f} .. p99 {jp99:.4f}")
print(f"       F435W median {np.median(newB):.4f}   F555W median {np.median(newV):.4f}")
was_ood = float(np.median(TorchNorm(old['F555W']['observed']).forward(
    torch.from_numpy(raw['F435W']['observed'].astype(np.float64))).numpy())) < oldV_p1
check("the OOD condition is removed", was_ood and jp1 <= np.median(newB) <= jp99,
      "B's median was below the V prior's p1; it is now inside the joint range")

print("\n" + "=" * W)
print("NOT ESTABLISHED BY THIS SCRIPT")
print("=" * W)
print("  Everything above is a property of the TRANSFORM, provable by arithmetic.")
print("  That the retrained prior then counts ~97 sources instead of 58 or 123 is")
print("  a PREDICTION. The encoding was one of two causes -- the f435w arm's")
print("  over-counting is in-distribution and this does not touch it.")
print("  The test is a joint two-band retrain scored against truth.")

print("\n" + "=" * W)
print("CONFIG BLOCK  (paste into both bands' yaml; identical in both)")
print("=" * W)
for k, v in (("observed_asinh_beta", BETA_O), ("observed_asinh_lo_s", LO_O),
             ("observed_asinh_hi_s", HI_O), ("ideal_asinh_beta", BETA_I),
             ("ideal_asinh_lo_s", 0.0), ("ideal_asinh_hi_s", HI_I)):
    print(f"  {k}: {v:.6f}")
print(f"\n{'ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED -- do not generate'}")
