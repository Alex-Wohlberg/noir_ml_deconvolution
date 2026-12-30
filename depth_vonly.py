"""
depth_vonly.py

Where do we really lose faint stars to the rival, once F435W is not a veto?

cmd_forced.py keeps a star only if BOTH bands pass --min-dchi2. The rival's own
catalogue (Monachesi et al. 2011) detects in F555W and measures F435W there. So
select on F555W alone, at a shared registered magnitude, and ask for recovery
of the rival's sources, with the chance rate from shifted catalogues removed.
VEGA magnitude = catalogue magnitude + 4.5457.

Usage: python depth_vonly.py
"""
import numpy as np
from scipy.spatial import cKDTree
q = lambda c: np.c_[c["x"], c["y"]]
for arm, zp in (("joint_t188", -.111), ("matched_t188", -.122)):
    z = np.load(f"faint_audit_out/{arm}_stack.npz"); o, r = z["ours"], z["rival"]
    m = lambda c: -2.5*np.log10(np.clip(c["cv"], 1e-9, None)/1279.) + 24.7093
    # zero point only sets the absolute axis; use the pipeline's own by matching below
    import json
    p = json.load(open("/home/alex/noir_ml/global/ml-decon/data/m32_fullj_f555w/meta.json"))["photometry"]
    m = lambda c: -2.5*np.log10(np.clip(c["cv"], 1e-9, None)/p["exptime"]) + p["stmag_zp"]
    mo, mr = m(o) - zp, m(r)
    print(f"\n{arm}: F555W-only selection, 1 px match, chance removed")
    print("  V_cat (VEGA)   rival n | recovered: any peak | and |dm|<0.75 | ours n  ratio | rival both-band cut keeps | ours both-band cut keeps")
    T = cKDTree(q(o))
    # brightest of our peaks within 1 px, not merely the nearest
    def look(pos, mref):
        hit = np.zeros(len(pos), bool); good = np.zeros(len(pos), bool)
        for i, L in enumerate(T.query_ball_point(pos, 1.0001)):
            if L: hit[i] = True; good[i] = abs(min(mo[L]) - mref[i]) < .75
        return hit, good
    for lo in np.arange(21.5, 24.5, .5):
        s = (mr >= lo) & (mr < lo+.5); so = (mo >= lo) & (mo < lo+.5)
        if s.sum() < 30: continue
        P = q(r[s]); h, g = look(P, mr[s]); ch = cg = 0
        for d in ((7, 5), (-6, 8), (9, -7), (-8, -9)):
            a, b = look(P + d, mr[s]); ch += a.mean()/4; cg += b.mean()/4
        f = lambda a, c: (a-c)/(1-c)
        print(f"  {lo:.1f} ({lo+4.55:.2f}) {s.sum():7d} |  {h.mean():.2f} -> {f(h.mean(),ch):.2f}      |  {g.mean():.2f} -> {f(g.mean(),cg):.2f} | {so.sum():6d} {so.sum()/s.sum():.2f} |  {np.mean((r['db'][s]>=100)&(r['dv'][s]>=100)):.2f}   | {np.mean((o['db'][so]>=100)&(o['dv'][so]>=100)):.2f}")
