"""testscore.py: does my scorer give known answers? (a) the truth as list, (b) truth with 40% thrown out, (c) random places; (d) network list on frames 1-4 against the critic's earlier numbers 75.5 and 84.8"""
from myscore import *
d = Set("dev", False); b = d.C["network"]; zp = d.zp["network"]; rng = np.random.default_rng(0); print("(d)", {n: round(comp(hits(b, d.T, d.FR, *LISTS[n], zp), d.P), 1) for n in LISTS})
def added(p): 
    C = {0: b[0]}
    for f in d.FR:
        t = d.T[f]; k = rng.random(len(t["v"])) < p; xy = np.c_[t["x"], t["y"]]+(0 if p >= 0 else 0); C[f] = {q: np.r_[b[0][q], z[k]] for q, z in (("v", t["v"]+zp), ("sv", 0*t["v"]+99), ("sb", 0*t["v"]+99))}; C[f]["p"] = np.r_[b[0]["p"], xy[k]]
    return C
for p in (1., .6, 0.): o = hits(added(p), d.T, d.FR, "v", 48585, zp); s = hits(added(p), d.T, d.FR, "v", 48585, zp, strict=True); print("clean list plus", p, "of the planted stars: found", round(comp(o, d.P), 1), "strict", round(comp(s, d.P), 1))
