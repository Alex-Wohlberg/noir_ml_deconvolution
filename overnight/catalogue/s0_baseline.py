from catlib import *
t0 = {m: {s: baseline(m, s) for s in (0,)+DEV} for m in ("rival", "avg4", "r0")}
for m in t0: print(m, "peaks", len(t0[m][0]["v"]), "zero points", {k: round(float(z), 3) for k, z in zeros(t0[m], DEV).items()})
report(t0, DEV, sizes=(0, 1, 2), colour=True)
