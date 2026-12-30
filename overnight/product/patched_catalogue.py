"""
patched_catalogue.py - the best catalogue available today, from runs that already exist.

 base   four-run average of the two-filter network (cmd_xb_cross_avg4), detected on the F435W+F555W stack as in every CMD so far
 patch  wherever the ONE-filter network (cmd_xb_solo) has a star of F555W < 19.5, its position and both magnitudes are used
        instead. The two-filter network loses 30-70% of the light of a few of these; the one-filter network never does.
 flags  1 = taken from solo;  2 = fainter than F555W 23: the colour is partly guessed, do not interpret it;
        4 = not in the equal-size list that was compared with the rival (below the F435W+F555W significance cut)
 e_*    typical errors at that magnitude, from planted stars in the real frame (rl_out/xb_avg_score.txt, 7 sigma list)

Magnitudes are on the rival's zero point in each filter and are NOT absolutely calibrated (the frame's EXPTIME is that of
one exposure of a mosaic). Usage (from mycode/): PYTHONPATH=. python overnight/product/patched_catalogue.py
"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.spatial import cKDTree
from check_scale_fix_detail import load, mad
CUT = 19.5; O = "overnight/product/"
if __name__ == "__main__":
    with ProcessPoolExecutor(2) as ex: A, S = ex.map(load, [("cmd_xb_cross_avg4", "m32_fullj_sc"), ("cmd_xb_solo", "m32_fullj_sc")])
    r, a, s = A["rival"], A["ours"], S["ours"]; n = int(r["k"].sum())
    def reg(c):   # rival's zero point, both filters, from stars of F555W 20-21.5
        d, j = cKDTree(c["p"]).query(r["p"]); g = (d <= 1.0001) & (r["v"] > 20) & (r["v"] < 21.5) & np.isfinite(r["b"])
        for m in "vb": z = np.median(c[m][j[g]]-r[m][g]); c[m] = c[m]-z; print(f"   zero point {m}: {z:+.3f}")
    for nm, c in (("average", a), ("solo", s)): print(nm); reg(c)
    w = lambda c: np.where(np.isfinite(c["b"]) & np.isfinite(c["v"]) & (c["b"] < 40), np.minimum(c["db"], c["dv"]), 0.)
    top = np.zeros(len(a["v"]), bool); top[np.argsort(-w(a))[:n]] = True
    br = np.flatnonzero((s["v"] < CUT) & (s["dv"] >= 100)); near = cKDTree(a["p"]).query_ball_point(s["p"][br], 2.); drop = np.zeros(len(top), bool); dv, lone = [], 0
    for i, q in zip(br, near):
        # only a source that can be this star, or a piece of it, is replaced: within 2 px and not a separate star that solo also has
        q = [k for k in q if cKDTree(np.delete(s["p"], i, 0)).query(a["p"][k])[0] > .5 or np.hypot(*(a["p"][k]-s["p"][i])) <= 1.0001]; drop[q] = True
        if q: dv.append(-2.5*np.log10(sum(10**(-.4*a["v"][k]) for k in q))-s["v"][i])
        else: lone += 1
    dv = np.array(dv); print(f"solo stars brighter than {CUT}: {len(br)}; replaced {drop.sum()} entries; {lone} had no counterpart; average minus solo: median {np.median(dv):+.3f}, dimmer by >0.39 mag (below 70% of the light): {(dv > .387).sum()}")
    left = np.flatnonzero((a["v"] < CUT) & ~drop); print(f"entries of the average brighter than {CUT} with no solo star, kept: {len(left)}")
    C = {k: np.concatenate([a[k][~drop], s[k][br]]) for k in ("p", "b", "v", "db", "dv")}; ps = np.r_[np.zeros((~drop).sum(), bool), np.ones(len(br), bool)]; tp = np.r_[top[~drop], np.ones(len(br), bool)]
    keep = (C["db"] >= 25) & (C["dv"] >= 25) & np.isfinite(C["b"]) & (C["b"] < 40); C = {k: x[keep] for k, x in C.items()}; ps, tp = ps[keep], tp[keep]; o = np.argsort(C["v"]); C = {k: x[o] for k, x in C.items()}; ps, tp = ps[o], tp[o]
    f = ps*1+(C["v"] > 23)*2+(~tp)*4; mg = np.array([21.25, 21.75, 22.25, 22.75, 23.25, 23.75]); ec = np.interp(C["v"], mg, [.065, .085, .088, .134, .161, .183])
    T = np.c_[np.arange(1, len(f)+1), C["p"], C["b"], C["v"], C["b"]-C["v"], ec, np.sqrt(C["db"]), np.sqrt(C["dv"]), f]
    np.savetxt(O+"m32_catalogue_patched.csv", T, delimiter=",", fmt=["%d", "%.0f", "%.0f", "%.3f", "%.3f", "%.3f", "%.3f", "%.1f", "%.1f", "%d"], header="id,x,y,f435w,f555w,colour,e_colour,snr_f435w,snr_f555w,flag", comments="")
    np.savez(O+"patched.npz", p=C["p"], b=C["b"], v=C["v"], flag=f, rp=r["p"][r["k"]], rb=r["b"][r["k"]], rv=r["v"][r["k"]], ab=a["b"][top], av=a["v"][top])
    print(f"catalogue: {len(f)} stars at >=5 sigma in both filters; {tp.sum()} in the equal-size list; flags: solo {(f & 1 > 0).sum()}, faint colour {(f & 2 > 0).sum()}")
    for nm, b, v in (("average", a["b"][top], a["v"][top]), ("patched", C["b"][tp], C["v"][tp]), ("rival", r["b"][r["k"]], r["v"][r["k"]])): c = b-v; print(f"  {nm:8s} n {len(v)}  colour spread: brighter than 19.5 {mad(c[v < 19.5]):.3f} (n{(v < 19.5).sum()}), 19-22 {mad(c[(v >= 19) & (v < 22)]):.3f}, <22 {mad(c[v < 22]):.3f}")
