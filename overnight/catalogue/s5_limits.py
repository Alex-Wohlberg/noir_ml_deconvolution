"""Where does each list end in brightness, and how do planted stars get in below that limit?"""
from feats import *
T = truth(DEV); S0 = (0,)+DEV; v = T["v"]
for m in ("avg4", "rival"):
    c = {s: cat(table(m, s)) for s in S0}; zp = zeros(c, DEV); a = np.sort(c[0]["v"][c[0]["sv"] > 0]-zp["v"]); print(m, "zero points", zp)
    for n in (18102, 30471, 48585, 70000):
        th = np.sort(c[0]["sv"])[-n]; k = c[0]["sv"] >= th; q = c[0]["v"][k]-zp["v"]; o = score(c, DEV, "V", n, 1.5, zp)
        print(f"  N={n} cut {th:.2f} sigma: list's own F555W 90/99% faintest {np.percentile(q, 90):.2f} {np.percentile(q, 99):.2f} | completeness by 0.25 mag from 22.5:", " ".join("%.2f"%comp(o, (v >= x) & (v < x+.25)) for x in np.arange(22.5, 25, .25)), "| median measured-true", " ".join("%+.2f"%np.nanmedian(o[3][(v >= x) & (v < x+.25)]) for x in np.arange(22.5, 24.5, .25)), "| counts/0.25 mag in list", np.histogram(q, np.arange(21, 24.6, .25))[0])
