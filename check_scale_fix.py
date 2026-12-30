"""
check_scale_fix.py

PASS/FAIL for the input-scale fix on the real full frame (joint prior).

Compares the rescaled run with the old joint run. The rival is a yardstick
here, NOT a truth: agreeing with it is evidence of consistency, not accuracy.

  1. COLOUR  red-clump colour (both bands dchi2 >= 100) within 0.05 mag of the
             rival's, and matched bright stars' median colour offset within 0.05.
  2. DEPTH   selecting on F555W alone, recovery of the rival's stars (1 px,
             chance matches removed) no more than 1 point below the old run in
             any bin from 22.5 to 24.0, after registering F555W zero points.
Also reported, not judged: F435W sources with no rival counterpart, colour
scatter, and star counts, so a colour win bought with lost stars is visible.

Usage: python check_scale_fix.py [--new DIR] [--new-prefix m32_fullj_sc]
"""
import argparse
from argparse import Namespace
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import cmd_forced as cf
from cmd_two_band import cmd_mode
R = Path("/home/alex/noir_ml/results/cmd_fullframe")
BINS = ((21.5, 22.), (22., 22.5), (22.5, 23.), (23., 23.5), (23.5, 24.))
SHIFT = ((7, 5), (-6, 8), (9, -7), (-8, -9))

def run(job):
    d, prefix = job
    B, cat, _ = cf.build(Namespace(run_dir=Path(d), data_prefix=prefix, nsigma=4., edge=4, with_observed=False))
    P = {b: B[b]["meta"]["photometry"] for b in cf.BANDS}
    mag = lambda c, k, b: -2.5*np.log10(np.clip(c[k], 1e-9, None)/P[b]["exptime"]) + P[b]["stmag_zp"]
    o, r = cat["ours"], cat["rival"]; xy = lambda c: np.c_[c["x"], c["y"]]
    bo, vo, br, vr = mag(o, "cb", "f435w"), mag(o, "cv", "f555w"), mag(r, "cb", "f435w"), mag(r, "cv", "f555w")
    T = cKDTree(xy(o)); dist, j = T.query(xy(r)); hit = dist <= 1.0001
    good = hit & (vr > 20) & (vr < 21.5); zp = np.median(vo[j[good]] - vr[good]); vreg = vo - zp
    out = dict(scale={b: B[b]["scale_a"] for b in cf.BANDS}, zpV=zp, counts=[], rec=[], err=[])
    ko, kr = [(c["db"] >= 100) & (c["dv"] >= 100) & (c["cb"] > 0) & (c["cv"] > 0) for c in (o, r)]
    out["clump"] = [cmd_mode((b-v)[k], v[k])[0] for b, v, k in ((bo, vo, ko), (br, vr, kr))]
    out["n"] = (int(ko.sum()), int(kr.sum()))
    m = hit & (vr > 20) & (vr < 22) & kr; dc = (bo[j[m]]-vo[j[m]]) - (br[m]-vr[m]); md = np.median(dc)
    # error from 256 px blocks: crowding makes neighbouring stars non-independent
    blk = (r["y"][m]//256*8 + r["x"][m]//256).astype(int); bm = np.array([np.median(dc[blk == b]) for b in np.unique(blk)])
    out["dcol"] = (md, bm.std(ddof=1)/len(bm)**.5, 1.4826*np.median(abs(dc-md)))
    for lo, hi in BINS:
        s = (vr >= lo) & (vr < hi); p = xy(r[s]); h = hit[s].mean()
        c = np.mean([(T.query(p + np.array(q))[0] <= 1.0001).mean() for q in SHIFT])
        out["rec"].append((h-c)/(1-c)); out["err"].append((h*(1-h)/s.sum())**.5/(1-c)); out["counts"].append((int(s.sum()), int(((vreg >= lo) & (vreg < hi)).sum())))
    sb = o["db"] >= 100; near = cKDTree(xy(r[r["db"] >= 25])).query(xy(o[sb]))[0] <= 1.5
    out["b_extra"] = (int(sb.sum()), int((~near).sum()))
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", default=R/"cmd_bands_full_joint"); ap.add_argument("--old-prefix", default="m32_fullj")
    ap.add_argument("--new", default=R/"cmd_bands_full_joint_sc"); ap.add_argument("--new-prefix", default="m32_fullj_sc")
    a = ap.parse_args()
    with ProcessPoolExecutor(2) as ex: O, N = ex.map(run, [(a.old, a.old_prefix), (a.new, a.new_prefix)])
    if abs(O["clump"][1]-N["clump"][1]) > .01 or [c[0] for c in O["counts"]] != [c[0] for c in N["counts"]]:
        raise SystemExit("REFUSING: the rival's own numbers differ between the two datasets; they must be identical")
    for n, x in (("old", O), ("new", N)):
        print(f"\n{n}: scales {x['scale']}  F555W zero point {x['zpV']:+.3f}")
        print(f"   clump colour ours {x['clump'][0]:+.3f}  rival {x['clump'][1]:+.3f}  difference {x['clump'][0]-x['clump'][1]:+.3f}")
        print(f"   matched stars F555W 20-22: colour offset {x['dcol'][0]:+.3f} +- {x['dcol'][1]:.3f}, scatter {x['dcol'][2]:.3f}")
        print(f"   both-band catalogue: ours {x['n'][0]}, rival {x['n'][1]};  F435W dchi2>=100: {x['b_extra'][0]}, no rival counterpart {x['b_extra'][1]}")
    print("\nF555W-only recovery of rival stars   old          new          change   ours/rival counts old, new")
    for i, (lo, hi) in enumerate(BINS):
        c, d = O["counts"][i], N["counts"][i]
        print(f"   {lo:.1f}-{hi:.1f} (n={c[0]:5d})            {O['rec'][i]:.3f}+-{O['err'][i]:.3f}  {N['rec'][i]:.3f}+-{N['err'][i]:.3f}  {N['rec'][i]-O['rec'][i]:+.3f}   {c[1]/c[0]:.2f}, {d[1]/d[0]:.2f}")
    colour = abs(N["clump"][0]-N["clump"][1]) <= .05 and abs(N["dcol"][0]) <= .05
    depth = min(N["rec"][i]-O["rec"][i] for i in range(2, 5)) >= -.01
    print(f"\nCOLOUR {'PASS' if colour else 'FAIL'}   DEPTH {'PASS' if depth else 'FAIL'}   OVERALL {'PASS' if colour and depth else 'FAIL'}")
