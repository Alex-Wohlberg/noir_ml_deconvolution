#!/usr/bin/env python3
"""
cmd_absolute_zeropoint.py

STEP 1 of the CMD zero-point audit. Agent 0 established that the ours-vs-rival
offsets are flat constants per band and that a constant CANNOT improve colour
scatter (nMAD is translation-invariant). It also warned that fitting a zero
point to l160/l640 is REGISTRATION TO THE RIVAL, not calibration.

This script asks whether an ABSOLUTE reference exists, and it does:

    ~/noir_ml/global/ml-decon/data/m32_sim/stars.dat       (input star list)
    ~/noir_ml/global/ml-decon/data/m32_sim/sim_*_truth.fits (its rendering)
    config/m32_sim.yaml on ml-decon origin/main             (the constants)

The simulator renders a star of VEGAMAG m as

    counts = 10**(-0.4*(m - ZP_band)) * T_band
    ZP = 25.187 (F435W) / 25.255 (F555W)   ACS/HRC infinite-aperture VEGAMAG
    T  = 45000  (F435W) / 80000  (F555W)   EFFECTIVE stack depth, calibrated by
                                           Knut Olsen against the REAL frames
                                           (NOT the header EXPTIME of 1279)

and that is verified below to 0.000 mag by re-measuring the truth rendering.
Meanwhile cmd_forced.py converts the same counts with the HEADER EXPTIME 1279
and the PHOTFLAM-derived STMAG zero point, so every magnitude in
cmd_catalogues.npz is ~4.48 / 4.55 mag too BRIGHT. That shift is COMMON to ours
and the rival, so it does not touch the differential -- but it is the thing that
makes an absolute statement possible at all.

Sections:
  A  absolute chain: verify, then place ours / rival / stars.dat on one axis
  B  per-band constant offsets vs the rival: bootstrap, match radius, magnitude
     range, and an F-test for a linear (colour/magnitude) term
  C  what registration buys: the per-bin LF ratio before/after, the CMD ridge
     line before/after, and the colour-nMAD invariance check
  D  apportionment: is the F435W offset ours or the rival's?

Pure re-analysis plus two FITS reads. No GPU, no solver, no training.

Usage:
    python cmd_absolute_zeropoint.py
"""
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path("/home/alex/noir_ml/results/cmd_fullframe/analysis")
ML = Path("/home/alex/noir_ml/global/ml-decon")
SIM = ML / "data/m32_sim"
ARMS = ("joint", "matched")
BANDS = ("f435w", "f555w")

# ---- the absolute system, from ml-decon origin/main:config/m32_sim.yaml -----
ZP_VEGA = {"f435w": 25.187, "f555w": 25.255}
T_EFF = {"f435w": 45000.0, "f555w": 80000.0}
# ---- what cmd_forced.py actually used, from the dataset meta.json ----------
ZP_CAT = {"f435w": 24.57534891938532, "f555w": 25.199960712395324}
T_CAT = {"f435w": 1279.0, "f555w": 1279.0}

# m_vega = m_catalogue + ABS_SHIFT[band]
ABS_SHIFT = {b: 2.5 * np.log10(T_EFF[b] / T_CAT[b]) + ZP_VEGA[b] - ZP_CAT[b]
             for b in BANDS}


def nmad(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(1.4826 * np.median(np.abs(v - np.median(v)))) if len(v) else np.nan


def load(tag):
    z = np.load(ROOT / f"cmd_out_ff_{tag}" / "cmd_catalogues.npz")
    return ({k[5:]: z[k] for k in z.files if k.startswith("ours_")},
            {k[6:]: z[k] for k in z.files if k.startswith("rival_")})


def xmatch(src, dst, r):
    """mutual-nearest within r px; src row -> dst row, -1 unmatched."""
    ps = np.column_stack([src["x"], src["y"]])
    pd = np.column_stack([dst["x"], dst["y"]])
    d_sd, i_sd = cKDTree(pd).query(ps, k=1, distance_upper_bound=r * (1 + 1e-9))
    ok = np.isfinite(d_sd) & (d_sd <= r)
    d_ds, i_ds = cKDTree(ps).query(pd, k=1, distance_upper_bound=r * (1 + 1e-9))
    okd = np.isfinite(d_ds) & (d_ds <= r)
    out = np.where(ok, i_sd, -1)
    for i in range(len(out)):
        j = out[i]
        if j >= 0 and not (okd[j] and i_ds[j] == i):
            out[i] = -1
    return out


def ridge(colour, mag, edges, min_n=25):
    """median colour in fixed magnitude bins -- the sequence ridge line."""
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (mag >= lo) & (mag < hi)
        out.append(np.median(colour[m]) if m.sum() >= min_n else np.nan)
    return np.array(out)


# =========================================================== A: the absolute
def section_A():
    print("=" * 78)
    print("A.  IS THERE AN ABSOLUTE REFERENCE?   -> YES")
    print("=" * 78)
    from astropy.io import fits

    print("\nA1. verify the simulator's count<->VEGAMAG chain on its own render")
    s = np.loadtxt(SIM / "stars.dat", skiprows=1)
    sx, sy, sb, sv = s[:, 0], s[:, 1], s[:, 2], s[:, 3]
    for band, mcol in (("f435w", sb), ("f555w", sv)):
        img = fits.getdata(SIM / f"sim_{band}_truth.fits").astype(np.float64)
        pred = 10 ** (-0.4 * (mcol - ZP_VEGA[band])) * T_EFF[band]
        print(f"   {band}: sum(image)={img.sum():.6e}  "
              f"sum(predicted)={pred.sum():.6e}  "
              f"ratio={img.sum()/pred.sum():.9f}")
        # brightest 200 isolated-enough stars, 3x3 box
        order = np.argsort(mcol)[:200]
        yy, xx = np.round(sy[order]).astype(int), np.round(sx[order]).astype(int)
        ok = (yy > 2) & (yy < img.shape[0] - 3) & (xx > 2) & (xx < img.shape[1] - 3)
        box = np.array([img[y - 1:y + 2, x - 1:x + 2].sum()
                        for y, x in zip(yy[ok], xx[ok])])
        rec = -2.5 * np.log10(box / T_EFF[band]) + ZP_VEGA[band]
        d = rec - mcol[order][ok]
        print(f"          3x3-box recovered minus catalogue: median "
              f"{np.median(d):+.4f}  nMAD {nmad(d):.4f}  (n={ok.sum()})")

    print("\nA2. the shift from cmd_catalogues.npz magnitudes to absolute VEGAMAG")
    for b in BANDS:
        print(f"   {b}: m_vega = m_cat + {ABS_SHIFT[b]:+.4f}   "
              f"[2.5log10({T_EFF[b]:.0f}/{T_CAT[b]:.0f})="
              f"{2.5*np.log10(T_EFF[b]/T_CAT[b]):+.4f}, "
              f"dZP={ZP_VEGA[b]-ZP_CAT[b]:+.4f}]")
    dcol = ABS_SHIFT["f435w"] - ABS_SHIFT["f555w"]
    print(f"   colour: (F435W-F555W)_vega = colour_cat {dcol:+.4f}")

    print("\nA3. where ours / rival / stars.dat sit on the ABSOLUTE axis")
    edges = np.arange(24.0, 27.01, 0.25)
    rows = []
    for tag in ARMS:
        ours, rival = load(tag)
        for name, c in (("ours", ours), ("rival", rival)):
            if name == "rival" and tag == "matched":
                continue
            m555 = c["m555"] + ABS_SHIFT["f555w"]
            col = c["colour"] + dcol
            rows.append((f"{tag}/{name}" if name == "ours" else "rival",
                         m555, col))
    m = (sv > 23.5) & (sv < 27.5)
    rows.append(("stars.dat", sv[m], (sb - sv)[m]))
    print(f"   {'set':16s} " + " ".join(f"{e:5.2f}" for e in edges[:-1]))
    for name, mg, cl in rows:
        rl = ridge(cl, mg, edges)
        print(f"   {name:16s} " + " ".join(
            "  .  " if not np.isfinite(v) else f"{v:+5.2f}" for v in rl))
    print("   (ridge-line colour F435W-F555W, VEGAMAG, in fixed F555W bins)")
    return dict(stars=(sx, sy, sb, sv), dcol=dcol)


# ================================================== B: fit the offsets
def ftest(x, y):
    """constant vs constant+slope. Returns (slope, F, p, dAIC)."""
    from scipy import stats
    n = len(x)
    r0 = y - y.mean()
    rss0 = float(r0 @ r0)
    X = np.column_stack([np.ones(n), x - x.mean()])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r1 = y - X @ beta
    rss1 = float(r1 @ r1)
    F = (rss0 - rss1) / (rss1 / (n - 2))
    p = float(stats.f.sf(F, 1, n - 2))
    dAIC = n * np.log(rss1 / rss0) + 2  # AIC(linear) - AIC(const)
    return float(beta[1]), float(F), p, float(dAIC)


def section_B():
    print()
    print("=" * 78)
    print("B.  THE PER-BAND CONSTANT OFFSETS (ours - rival), FITTED")
    print("=" * 78)
    rng = np.random.default_rng(0)
    fitted = {}
    for tag in ARMS:
        ours, rival = load(tag)
        print(f"\n--- {tag}")
        print(f"   {'r[px]':>6s} {'n':>6s}  "
              f"{'dm435':>18s}  {'dm555':>18s}  {'dcolour':>9s}")
        for r in (1.0, 1.5, 2.0):
            idx = xmatch(ours, rival, r)
            k = idx >= 0
            j = idx[k]
            d435 = ours["m435"][k] - rival["m435"][j]
            d555 = ours["m555"][k] - rival["m555"][j]
            med = {}
            for nm, d in (("435", d435), ("555", d555)):
                bs = np.array([np.median(rng.choice(d, len(d), replace=True))
                               for _ in range(400)])
                med[nm] = (float(np.median(d)), float(bs.std()), nmad(d))
            print(f"   {r:6.1f} {k.sum():6d}  "
                  f"{med['435'][0]:+.4f}+-{med['435'][1]:.4f} "
                  f"(nMAD {med['435'][2]:.4f})  "
                  f"{med['555'][0]:+.4f}+-{med['555'][1]:.4f} "
                  f"(nMAD {med['555'][2]:.4f})  "
                  f"{med['435'][0]-med['555'][0]:+.4f}")
            if r == 1.5:
                fitted[tag] = dict(d435=med["435"], d555=med["555"],
                                   n=int(k.sum()),
                                   arr=(d435, d555,
                                        rival["m555"][j], rival["m435"][j],
                                        rival["colour"][j],
                                        ours["m435"][k], ours["m555"][k]))
        d435, d555, rm555, rm435, rcol, om435, om555 = fitted[tag]["arr"]
        print(f"   r=1.5 adopted.  stability vs magnitude range (median d):")
        for lo, hi in ((18.0, 20.0), (20.0, 21.0), (21.0, 21.5),
                       (21.5, 22.0), (22.0, 23.0)):
            m = (rm555 >= lo) & (rm555 < hi)
            if m.sum() < 30:
                continue
            print(f"      m555_rival {lo:5.2f}-{hi:5.2f}  n={m.sum():5d}  "
                  f"d435 {np.median(d435[m]):+.4f}  "
                  f"d555 {np.median(d555[m]):+.4f}  "
                  f"dcol {np.median(d435[m])-np.median(d555[m]):+.4f}")
        print("   is a LINEAR term justified?  (F-test on the mean, 1 vs 2 par)")
        print("   NOTE: regressing d_b = m_b,ours - m_b,rival ON m_b,rival is")
        print("   BIASED -- the rival's own measurement noise enters the")
        print("   response with a minus sign, so cov = -var(noise) and a")
        print("   spurious NEGATIVE slope appears.  The honest predictor is the")
        print("   OTHER band's magnitude (independent noise) or the arithmetic")
        print("   mean of the two estimates.  Both are shown; the biased one is")
        print("   marked [BIASED] and must not be used.")
        probes = (
            ("d435", d435, rm435, "m435_rival   [BIASED]"),
            ("d435", d435, 0.5 * (om435 + rm435), "mean(m435)   [BIASED]"),
            ("d435", d435, rm555, "m555_rival   [clean]"),
            ("d555", d555, rm555, "m555_rival   [BIASED]"),
            ("d555", d555, rm435, "m435_rival   [clean]"),
            ("dcol", d435 - d555, rcol, "colour_rival [BIASED]"),
            ("dcol", d435 - d555, 0.5 * (rm435 + rm555), "mean mag     [clean]"),
        )
        for nm, d, xv, xn in probes:
            sl, F, p, dAIC = ftest(xv, d)
            span = float(np.percentile(xv, 98) - np.percentile(xv, 2))
            tot = sl * span
            clean = "clean" in xn
            verdict = ("JUSTIFIED" if (clean and p < 1e-3 and abs(tot) > 0.05)
                       else ("no" if clean else "--"))
            print(f"      {nm} vs {xn:22s} slope {sl:+.4f}/mag "
                  f"(={tot:+.3f} over {span:.2f} mag)  "
                  f"F={F:7.1f} p={p:.1e}  -> {verdict}")
    return fitted


# ============================================ C: what registration buys
def section_C(fitted, dcol):
    print()
    print("=" * 78)
    print("C.  WHAT THE REGISTRATION ACTUALLY BUYS")
    print("=" * 78)
    edges = np.arange(18.0, 23.01, 0.5)
    for tag in ARMS:
        ours, rival = load(tag)
        s435 = fitted[tag]["d435"][0]
        s555 = fitted[tag]["d555"][0]
        print(f"\n--- {tag}   (registration: m435 -= {s435:+.4f}, "
              f"m555 -= {s555:+.4f})")
        om_raw = ours["m555"]
        om_reg = ours["m555"] - s555
        rv = rival["m555"]
        hr, _ = np.histogram(rv, edges)
        h0, _ = np.histogram(om_raw, edges)
        h1, _ = np.histogram(om_reg, edges)
        print("   C1. per-bin LF ratio ours/rival, fixed shared F555W bin edges")
        print(f"      {'bin':>13s} {'rival':>6s} {'ours_raw':>9s} "
              f"{'ours_reg':>9s} {'ratio_raw':>10s} {'ratio_reg':>10s}")
        for i in range(len(hr)):
            if hr[i] == 0 and h0[i] == 0:
                continue
            rr = h0[i] / hr[i] if hr[i] else np.nan
            r1 = h1[i] / hr[i] if hr[i] else np.nan
            print(f"      {edges[i]:5.2f}-{edges[i+1]:5.2f} {hr[i]:6d} "
                  f"{h0[i]:9d} {h1[i]:9d} "
                  f"{rr:10.3f} {r1:10.3f}")
        tot = len(om_raw) / len(rv)
        print(f"      {'TOTAL':>13s} {len(rv):6d} {len(om_raw):9d} "
              f"{len(om_reg):9d} {tot:10.3f} {tot:10.3f}")
        print("      (total count is invariant: a shift moves stars between "
              "bins, it does not create them)")

        print("   C2. sequence ridge line (median colour in fixed F555W bins)")
        cedge = np.arange(19.0, 22.51, 0.5)
        rl_r = ridge(rival["colour"], rv, cedge)
        rl_0 = ridge(ours["colour"], om_raw, cedge)
        sc = s435 - s555
        rl_1 = ridge(ours["colour"] - sc, om_reg, cedge)
        print(f"      {'bin':>13s} {'rival':>8s} {'ours_raw':>9s} "
              f"{'ours_reg':>9s} {'d_raw':>7s} {'d_reg':>7s}")
        for i in range(len(rl_r)):
            if not np.isfinite(rl_r[i]):
                continue
            print(f"      {cedge[i]:5.2f}-{cedge[i+1]:5.2f} {rl_r[i]:+8.3f} "
                  f"{rl_0[i]:+9.3f} {rl_1[i]:+9.3f} "
                  f"{rl_0[i]-rl_r[i]:+7.3f} {rl_1[i]-rl_r[i]:+7.3f}")
        print(f"      pooled |d| raw {np.nanmean(np.abs(rl_0-rl_r)):.4f} "
              f"-> reg {np.nanmean(np.abs(rl_1-rl_r)):.4f}")
        print(f"      clump/red-giant colour shift applied: {sc:+.4f}")

        print("   C3. colour nMAD invariance (must be EXACTLY unchanged)")
        a = nmad(ours["colour"])
        b = nmad(ours["colour"] - sc)
        print(f"      ours colour nMAD {a:.6f} -> {b:.6f}   "
              f"delta {b-a:+.2e}   rival {nmad(rival['colour']):.6f}")


# ============================================ D: whose zero point is wrong
def section_D(stars, dcol):
    print()
    print("=" * 78)
    print("D.  IS THE F435W OFFSET OURS OR THE RIVAL'S?")
    print("=" * 78)
    sx, sy, sb, sv = stars
    print("\nD1. absolute test: each catalogue vs stars.dat, independently.")
    print("    Both are placed on VEGAMAG by the SIM's verified chain; the")
    print("    comparison is the ridge line, which is a property of the")
    print("    population and needs no positional match.")
    cedge = np.arange(24.0, 27.01, 0.5)
    m = (sv > 23.0) & (sv < 28.0)
    rl_s = ridge((sb - sv)[m], sv[m], cedge)
    print(f"    {'bin(F555W_vega)':>16s} {'stars.dat':>10s} "
          f"{'joint':>8s} {'matched':>8s} {'rival':>8s}")
    cols = {}
    for tag in ARMS:
        ours, rival = load(tag)
        cols[tag] = ridge(ours["colour"] + dcol,
                          ours["m555"] + ABS_SHIFT["f555w"], cedge)
        cols["rival"] = ridge(rival["colour"] + dcol,
                              rival["m555"] + ABS_SHIFT["f555w"], cedge)
    for i in range(len(rl_s)):
        f = lambda v: "   .   " if not np.isfinite(v) else f"{v:+7.3f}"
        print(f"    {cedge[i]:7.2f}-{cedge[i+1]:5.2f}  {f(rl_s[i]):>10s} "
              f"{f(cols['joint'][i]):>8s} {f(cols['matched'][i]):>8s} "
              f"{f(cols['rival'][i]):>8s}")
    ov = np.isfinite(rl_s)
    for k in ("joint", "matched", "rival"):
        d = cols[k] - rl_s
        d = d[ov & np.isfinite(cols[k])]
        if len(d):
            print(f"    mean colour residual vs stars.dat  {k:8s} "
                  f"{d.mean():+.4f}  (n_bins={len(d)})")

    print("\nD2. absolute magnitude-scale test: the red clump.")
    print("    M32 field F1, DMOD=24.3 (config/m32_sim.par). The clump is a")
    print("    standard candle, so its F555W is predicted by stars.dat.")
    import sys
    sys.path.insert(0, "/home/alex/noir_ml/mycode")
    from cmd_two_band import cmd_mode
    mm = (sv > 23.0) & (sv < 28.0)
    cc, cm = cmd_mode((sb - sv)[mm], sv[mm])
    print(f"    stars.dat  clump colour {cc:+.3f}  F555W {cm:.3f}")
    for tag in ARMS:
        ours, rival = load(tag)
        for nm, c in (("ours", ours), ("rival", rival)):
            if nm == "rival" and tag == "matched":
                continue
            a, b = cmd_mode(c["colour"] + dcol,
                            c["m555"] + ABS_SHIFT["f555w"])
            lab = f"{tag}/ours" if nm == "ours" else "rival"
            print(f"    {lab:10s} clump colour {a:+.3f}  F555W {b:.3f}   "
                  f"[dF555W {b-cm:+.3f}, dcolour {a-cc:+.3f}]")

    print("\nD3. is the offset brightness-dependent the way an asinh top-end")
    print("    normalisation error would be?  (halo lives in the top ~5%)")
    for tag in ARMS:
        ours, rival = load(tag)
        idx = xmatch(ours, rival, 1.5)
        k = idx >= 0
        j = idx[k]
        d435 = ours["m435"][k] - rival["m435"][j]
        d555 = ours["m555"][k] - rival["m555"][j]
        rm = rival["m555"][j]
        q = np.percentile(rm, [0, 5, 20, 50, 80, 95, 100])
        print(f"    {tag}: by rival F555W percentile")
        for i in range(len(q) - 1):
            s = (rm >= q[i]) & (rm <= q[i + 1])
            print(f"       {q[i]:5.2f}-{q[i+1]:5.2f} n={s.sum():5d}  "
                  f"d435 {np.median(d435[s]):+.4f}  "
                  f"d555 {np.median(d555[s]):+.4f}")


def main():
    info = section_A()
    fitted = section_B()
    section_C(fitted, info["dcol"])
    section_D(info["stars"], info["dcol"])
    print()
    print("=" * 78)


if __name__ == "__main__":
    main()
