"""
tile_edge_test.py

Do we lose or distort stars near the borders of the 128 px solve tiles?

The full frame is solved as independent 128 px tiles, and the network (reach
+-42 px) is zero-padded at the borders in both training and inference. The rival
was deconvolved whole, so its stars are an edge-blind reference: recovery and
flux ratio should not depend on distance to OUR tile border.

Usage: python tile_edge_test.py
"""
import json
import numpy as np
from scipy.spatial import cKDTree
q = lambda c: np.c_[c["x"], c["y"]]
p = json.load(open("/home/alex/noir_ml/global/ml-decon/data/m32_fullj_f555w/meta.json"))["photometry"]
m = lambda c, k: -2.5*np.log10(np.clip(c[k], 1e-9, None)/p["exptime"]) + p["stmag_zp"]
for arm, zp in (("joint_t188", -.111), ("matched_t188", -.122)):
    z = np.load(f"faint_audit_out/{arm}_stack.npz"); o, r = z["ours"], z["rival"]
    mr = m(r, "cv"); T = cKDTree(q(o)); e = lambda c: np.minimum.reduce([c["x"]%128, 127-c["x"]%128, c["y"]%128, 127-c["y"]%128])
    er, eo = e(r), e(o)
    print(f"\n{arm}  (chance-corrected recovery of rival stars; ours/rival flux nMAD)")
    for lo, hi in ((20, 22), (22, 23), (23, 23.5)):
        for a, b in ((0, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 64)):
            s = (mr >= lo) & (mr < hi) & (er >= a) & (er < b)
            if s.sum() < 40: continue
            P = q(r[s]); d, j = T.query(P); h = d <= 1.0001
            c = np.mean([(T.query(P + v)[0] <= 1.0001).mean() for v in ((7,5),(-6,8),(9,-7),(-8,-9))])
            out = []
            for k in ("cv", "cb"):
                f = m(o[j[h]], k) - m(r[s][h], k); md = np.median(f); out.append(f"{md:+.3f}/{1.4826*np.median(abs(f-md)):.3f}")
            print(f"  V {lo}-{hi} edge {a:2d}-{b:2d}px n {s.sum():5d}  rec {(h.mean()-c)/(1-c):.3f} +- {np.sqrt(h.mean()*(1-h.mean())/s.sum()):.3f}  dV/nMAD {out[0]}  dB {out[1]}")
