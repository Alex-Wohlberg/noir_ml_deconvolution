"""scale.py: light of the rival's image against the network's, clean frame only (no planted star used): 3x3 light of the same well separated stars"""
import sys; sys.path.insert(0, "/home/alex/noir_ml/mycode/overnight/2026-12-29_night/confirm"); from myscore import *
n, r = M.base(0), rivalcat(0); print("entries", len(n["v"]), len(r["v"]), "with F555W S/N > 1:", (n["sv"] > 1).sum(), (r["sv"] > 1).sum()); d2 = cKDTree(n["p"][n["sv"] > 2]).query(n["p"], k=2)[0][:, 1]; d, j = cKDTree(r["p"]).query(n["p"]); c = np.load(fitfile(0)); g = ~c["added"]; df, jf = cKDTree(c["start"][g]).query(n["p"])
for lo, hi in ((10, 20), (20, 60), (60, 200), (200, 1000)):
    k = (d2 > 5) & (d < .7) & (df < 1e-3) & (n["sv"] >= lo) & (n["sv"] < hi) & (n["sb"] > 3); o = []
    for b, key in ((0, "b"), (1, "v")): x = 10**(-.4*(r[key][j[k]]-n[key][k])); y = 10**(-.4*(r[key][j[k]]-M.mag(c["f"][g][jf[k], b]/M.SC[b], (S.B, S.V)[b]))); o.append(f"{'F435W F555W'.split()[b]} rival/network {np.median(x):.3f}, rival/fitted light {np.median(y):.3f}")
    print(f"S/N {lo}-{hi}, {k.sum()} stars: "+"; ".join(o))
