from s14_two import *
T = truth(DEV); S0 = (0,)+DEV; CFG = (("V", 1), ("both", 1), ("V", 2), ("both", 2)); v = T["v"]; m = "avg4"; ref = {"cats": {s: baseline(m, s) for s in S0}}
for cut in (4, 6, 9, 14):
    r = {s: two(m, s, cut) for s in S0}; line(f"{m} two-scale {cut} +{r[0][1]}", {s: q[0] for s, q in r.items()}, ref, T, CFG)
    o = score({s: q[0] for s, q in r.items()}, DEV, "V", 30471, 1.5); print("      22.5-23 at 1.5 px %+.1f  21-22.5 %+.1f"%(diff(o, ref["V", 1, 1.5], (v >= 22.5) & (v < 23))[0], diff(o, ref["V", 1, 1.5], v < 22.5)[0]), flush=True)
