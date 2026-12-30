"""
gain_paired.py

Did the simulation's brightness factor find more stars on the real frames?
Same frames and solver seeds with and without it, so the difference is the
setting alone. Pooled over F555W 22.5-24 (and 21-22.5), equal catalogue size.
"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import ast_score as A, ast_diagnose as G
ARMS = {"gain 1.0": str(A.R/"cmd_bands_full_joint_sc"), "gain sim": str(A.R/"cmd_gain_joint_sc"), "rival": None}
def job(x):
    arm, s, sig = x
    if arm != "rival": G.BASE, G.RUNS = ARMS[arm], [""]
    return G.cat(("rival" if arm == "rival" else "ours", s, 0, sig))
if __name__ == "__main__":
    sig = A.noise(); J = [(m, s, sig) for m in ARMS for s in ("",)+G.S]
    with ProcessPoolExecutor(3) as ex: cats = dict(zip([j[:2] for j in J], ex.map(job, J)))
    v = np.concatenate([G.T[s]["v"] for s in G.S]); zp = {m: G.zero(cats, m) for m in ARMS}; print("F555W zero points", {m: round(float(z), 3) for m, z in zp.items()})
    for name, rk in G.RANK.items():
        for cut in (10, 7, 5):
            n = int((rk(cats["rival", ""]) >= cut).sum()); o = {m: G.hits(cats, m, rk, n, zp[m]) for m in ARMS}
            for lab, P in (("21-22.5", v < 22.5), ("22.5-24", (v >= 22.5) & (v < 24))):
                c = {m: (o[m][0][P].mean()-o[m][1][P].mean())/(1-o[m][1][P].mean()) for m in ARMS}; se = lambda a, b: (o[a][0]*1.-o[b][0])[P].std()/P.sum()**.5
                print(f"{name:9s} N={n:5d} {lab}: "+"  ".join(f"{m} {c[m]:.3f}" for m in ARMS)+f" | sim-1.0 {c['gain sim']-c['gain 1.0']:+.3f}+-{se('gain sim','gain 1.0'):.3f} | sim-rival {c['gain sim']-c['rival']:+.3f}+-{se('gain sim','rival'):.3f}")
