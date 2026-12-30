"""
faint_audit_real.py

Does our REAL-frame reconstruction lose faint stars to the rival deconvolution?

For each of the four full-frame arms, take every rival source, bin it by the
rival's magnitude, and ask what fraction has one of our sources within 1 px.
The chance rate (same match against a shifted catalogue) is measured per bin
and divided out. The reverse question is asked too. Agreement with the rival is
NOT accuracy: the rival is another deconvolution, not a truth.

Two catalogues are matched differently on purpose:
  stack   : every S/N-stack detection, no significance cut -> "is it there?"
  cut100  : both bands dchi2 >= 100 -> "does it reach the CMD?"
Also bins by distance to the nearest bright star (Jixian's slide-13 diagnostic).

Usage: python faint_audit_real.py
"""
import json
from argparse import Namespace
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import cmd_forced as cf

R = Path("/home/alex/noir_ml/results/cmd_fullframe")
ARMS = {"joint_t188": ("cmd_bands_full_joint", "m32_fullj"),
        "joint_t75": ("cmd_bands_full_joint_t75", "m32_fullj"),
        "matched_t75": ("cmd_bands_full_matched", "m32_fullbm,m32_full"),
        "matched_t188": ("cmd_bands_full_matched_t188", "m32_fullbm,m32_full")}
EDGES = np.arange(19.0, 24.01, 0.5)


def near(a, b, r=1.0):
    d, i = cKDTree(np.c_[b["x"], b["y"]]).query(np.c_[a["x"], a["y"]])
    return d <= r + 1e-9, i


def corrected(hit, chance):
    return (hit - chance) / max(1 - chance, 1e-9)


out = {}
for arm, (run, prefix) in ARMS.items():
    B, cat, _ = cf.build(Namespace(run_dir=R / run, data_prefix=prefix,
                                   nsigma=4.0, edge=4, with_observed=False))
    def mag(c, k, b):
        p = B[b]["meta"]["photometry"]
        with np.errstate(all="ignore"):
            return -2.5 * np.log10(np.where(c[k] > 0, c[k], np.nan) / p["exptime"]) + p["stmag_zp"]
    o, r = cat["ours"], cat["rival"]
    np.savez(f"faint_audit_out/{arm}_stack.npz", ours=o, rival=r)
    mo, mr = mag(o, "cv", "f555w"), mag(r, "cv", "f555w")
    ok, i = near(r, o)
    bright = ok & (mr < 21.5) & np.isfinite(mo[i])
    zp = np.median(mo[i][bright] - mr[bright]); mo = mo - zp
    oc = (o["db"] >= 100) & (o["dv"] >= 100); rc = (r["db"] >= 100) & (r["dv"] >= 100)
    sh = r.copy(); chance = np.zeros(len(r))
    chc = np.zeros(len(r))
    for dx, dy in [(7, 5), (-6, 8), (9, -7), (-8, -9)]:
        s = r.copy(); s["x"] += dx; s["y"] += dy
        chance += near(s, o)[0] / 4; chc += near(s, o[oc])[0] / 4
    okc, _ = near(r, o[oc]); back, _ = near(o, r)
    print(f"\n### {arm}: stack ours {len(o)} rival {len(r)} | cut100 ours {oc.sum()} rival {rc.sum()} | V zp {zp:+.3f}")
    print(" rival F555W     n   in-stack(corr)  in-cut100(corr) | n_ours  ours/rival | dmag med  nMAD")
    rows = []
    for a, b in zip(EDGES[:-1], EDGES[1:]):
        s = rc & (mr >= a) & (mr < b); so = oc & (mo >= a) & (mo < b)
        if s.sum() < 15: continue
        f1, f2 = corrected(ok[s].mean(), chance[s].mean()), corrected(okc[s].mean(), chc[s].mean())
        m = s & ok; d = (mo[i] - mr)[m]; d = d[np.isfinite(d)]
        md = np.median(d); nm = 1.4826 * np.median(abs(d - md))
        print(f" {a:.1f}-{b:.1f} {s.sum():6d}   {f1:8.3f}       {f2:8.3f}       | {so.sum():6d} {so.sum()/s.sum():7.2f}    | {md:+.3f} {nm:.3f}")
        rows.append([a, int(s.sum()), f1, f2, int(so.sum()), md, nm])
    B0 = rc & (mr < 20.75); T = cKDTree(np.c_[r["x"][B0], r["y"][B0]])
    fd = T.query(np.c_[r["x"], r["y"]])[0]
    print(" faint rival (22.0-23.0) by distance to nearest star brighter than 20.75:")
    ring = []
    for a, b in [(1.1, 3), (3, 5), (5, 8), (8, 12), (12, 20), (20, 60)]:
        s = rc & (mr > 22.0) & (mr < 23.0) & (fd >= a) & (fd < b)
        if s.sum() < 10: continue
        f1 = corrected(ok[s].mean(), chance[s].mean()); f2 = corrected(okc[s].mean(), chc[s].mean())
        m = s & ok; g = np.nansum(o["cv"][i][m]) * 10**(0.4*zp) / np.nansum(r["cv"][m])
        print(f"   {a:4.1f}-{b:<4.0f}px n={s.sum():5d} in-stack {f1:.3f} in-cut {f2:.3f} flux ours/rival (matched) {g:.2f}")
        ring.append([a, b, int(s.sum()), f1, f2, g])
    out[arm] = dict(zp=zp, rows=rows, ring=ring)
json.dump(out, open("faint_audit_out/real.json", "w"), indent=1, default=float)
