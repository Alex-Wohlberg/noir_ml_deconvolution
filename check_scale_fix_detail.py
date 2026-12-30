"""
check_scale_fix_detail.py

Follow-up to check_scale_fix.py: is the depth gain real, and what was lost?
Four arms (old joint, rescaled joint, matched t75) against the rival:
  A  F555W-only recovery that also requires the magnitude to agree (|dm|<0.5),
     with total detections, so a gain from merely scattering more peaks shows up
  B  recovery of the rival's own BOTH-BAND stars in our both-band catalogue
  C  what the both-band stars no longer present were: did the rival have them?
  D  colour offset and scatter of matched stars by magnitude (a tilt check)
  E  whole-catalogue colour MAD at MATCHED COUNT and at one registered limit
The rival is a yardstick, not a truth.

Usage: python check_scale_fix_detail.py
"""
from argparse import Namespace
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.spatial import cKDTree
import cmd_forced as cf
from check_scale_fix import R, SHIFT
ARMS = {"joint old": ("cmd_bands_full_joint", "m32_fullj"), "joint fixed": ("cmd_bands_full_joint_sc", "m32_fullj_sc"),
        "matched": ("cmd_bands_full_matched", "m32_fullbm,m32_full")}
mad = lambda x: 1.4826*np.median(abs(x-np.median(x)))
def load(job):
    B, cat, _ = cf.build(Namespace(run_dir=R/job[0], data_prefix=job[1], nsigma=4., edge=4, with_observed=False)); out = {}
    for n, c in cat.items():
        m = [-2.5*np.log10(np.clip(c[k], 1e-9, None)/B[b]["meta"]["photometry"]["exptime"]) + B[b]["meta"]["photometry"]["stmag_zp"] for k, b in (("cb", "f435w"), ("cv", "f555w"))]
        out[n] = dict(p=np.c_[c["x"], c["y"]], b=m[0], v=m[1], k=(c["db"] >= 100) & (c["dv"] >= 100) & (c["cb"] > 0) & (c["cv"] > 0), db=c["db"], dv=c["dv"])
    return out
if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex: D = dict(zip(ARMS, ex.map(load, ARMS.values())))
    bins = np.arange(21.5, 24, .5); both = {}
    for n, d in D.items():
        o, r = d["ours"], d["rival"]; T = cKDTree(o["p"]); q, j = T.query(r["p"]); hit = q <= 1.0001
        g = hit & (r["v"] > 20) & (r["v"] < 21.5); zp = np.median(o["v"][j[g]]-r["v"][g]); ov = o["v"]-zp
        def rec(tree, vv, s):
            f = lambda p: (lambda a, i: (a <= 1.0001) & (abs(vv[np.minimum(i, len(vv)-1)]-r["v"][s]) < .5))(*tree.query(p))
            h = f(r["p"][s]).mean(); c = np.mean([f(r["p"][s]+np.array(x)).mean() for x in SHIFT]); return (h-c)/(1-c)
        print(f"\n{n}: stack detections {len(o['v'])}, F555W dchi2>=25: {(o['dv']>=25).sum()}, both-band {o['k'].sum()} (rival {r['k'].sum()})")
        print("  A V-only, |dm|<0.5 :", " ".join(f"{lo:.1f}:{rec(T, ov, (r['v']>=lo)&(r['v']<lo+.5)):.3f}" for lo in bins))
        K = o["k"]; TK = cKDTree(o["p"][K]); print("  B both-band stars  :", " ".join(f"{lo:.1f}:{rec(TK, ov[K], s):.3f}(n{s.sum()})" for lo in bins[:4] for s in [r["k"]&(r["v"]>=lo)&(r["v"]<lo+.5)] if s.sum() > 30))
        for lo, hi in ((20, 21), (21, 22), (22, 22.5), (22.5, 23)):
            s = r["k"] & hit & (r["v"] >= lo) & (r["v"] < hi); s[s] = K[j[s]]; e = (o["b"][j[s]]-o["v"][j[s]])-(r["b"][s]-r["v"][s]); print(f"  D V {lo}-{hi}: colour offset {np.median(e):+.3f} scatter {mad(e):.3f} n {s.sum()}")
        a, t = np.argsort(ov[K]), np.argsort(r["v"][r["k"]]); co, cr = (o["b"]-o["v"])[K][a], (r["b"]-r["v"])[r["k"]][t]; m = 12000
        L = (ov[K][a] < 22).sum(), (r["v"][r["k"]][t] < 22).sum(); print(f"  E colour MAD, brightest {m}: ours {mad(co[:m]):.3f} rival {mad(cr[:m]):.3f};  V<22: ours {mad(co[:L[0]]):.3f} (n{L[0]}) rival {mad(cr[:L[1]]):.3f} (n{L[1]})")
        both[n] = (o["p"][K], ov[K], r)
    (p0, v0, r), (p1, v1, _) = both["joint old"], both["joint fixed"]
    gone = cKDTree(p1).query(p0)[0] > 1.5; tr = cKDTree(r["p"][(r["dv"] >= 25) & (r["db"] >= 25)]); c = tr.query(p0[gone])[0] <= 1.5; ch = np.mean([(tr.query(p0[gone]+np.array(x))[0] <= 1.5).mean() for x in SHIFT])
    print(f"\nC old both-band stars absent from the fixed both-band catalogue: {gone.sum()}, median V {np.median(v0[gone]):.2f}; rival has {c.mean():.2f} of them (chance {ch:.2f})")
    new = cKDTree(p0).query(p1)[0] > 1.5; print(f"  newly present: {new.sum()}, median V {np.median(v1[new]):.2f}; rival has {(tr.query(p1[new])[0]<=1.5).mean():.2f}")
