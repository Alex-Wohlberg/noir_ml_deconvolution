"""The one test of CANDIDATES.md. args: frames (1,2 as rehearsal; 3,4 with FINAL=1)."""
from improved_catalogue import *
S = tuple(int(a) for a in sys.argv[1].split(",")); S0 = (0,)+S; T = truth(S); v = T["v"]; col = T["b"]-T["v"]; rng = np.random.default_rng(0)
sets = {k: {s: catalogue(s, k) for s in S0} for k in ("rival", "R1", "R2", "avg4", "A", "B")}; Z = {k: zeros(c, S) for k, c in sets.items()}
R = {"22.5-24": (22.5, 24), "21-22.5": (21, 22.5), "22.5-23": (22.5, 23), "23-23.5": (23, 23.5), "23.5-24": (23.5, 24)}; L = {"V": (30471, 48585, 70000), "both": (17527, 26542)}; ok1 = {}
print("frames", S, "zero points", {k: {a: round(float(b), 3) for a, b in z.items()} for k, z in Z.items()})
for name in L:
    for n in L[name]:
        for rad in (1., 1.5):
            o = {m: score(c, S, name, n, rad, Z[m]) for m, c in sets.items()}; print(f"\n{name} N={n} {rad}px  completeness 22.5-24: "+"  ".join(f"{m} {100*comp(x, (v >= 22.5) & (v < 24)):.1f}" for m, x in o.items()))
            for a, b in (("A", "avg4"), ("B", "avg4"), ("R1", "rival"), ("avg4", "rival"), ("A", "rival"), ("B", "rival"), ("A", "R1"), ("B", "R1"), ("B", "R2")):
                d = {k: diff(o[a], o[b], (v >= x) & (v < y)) for k, (x, y) in R.items()}; print(f"  {a:>4s} - {b:6s}", "  ".join("%s %+5.1f+-%.1f" % (k, *q) for k, q in d.items()))
                if b == "avg4": ok1[a, name, n, rad] = d["22.5-24"][0] > 2*d["22.5-24"][1]
o = {m: score(c, S, "V", 30471, 1., Z[m])[2] for m, c in sets.items()}; sl = lambda r, i: np.polyfit(col[i], np.clip(r[i], -1, 1), 1)[0]; bins = np.arange(21, 24, .5)
print("\nCOLOURS, F555W-only N=30471, 1 px: scatter(bias) per bin | pull 21-22.5, 22.5-24")
allok = np.all([np.isfinite(r) for r in o.values()], 0)
for m, r in o.items(): print(f"  {m:6s}", " ".join(f"{mad(r[g]):.3f}({np.median(r[g]):+.3f})" for lo in bins for g in [allok & (v >= lo) & (v < lo+.5)]), "|", " ".join(f"{sl(r, np.flatnonzero(allok & (v >= a) & (v < b))):+.3f}" for a, b in ((21, 22.5), (22.5, 24))))
for a in ("A", "B"):
    k = np.isfinite(o[a]) & np.isfinite(o["avg4"]); bad = []; txt = []
    for lo in bins:
        i = np.flatnonzero(k & (v >= lo) & (v < lo+.5)); f = lambda j: (mad(o[a][j])-mad(o["avg4"][j]), abs(np.median(o[a][j]))-abs(np.median(o["avg4"][j]))); d = f(i); e = np.std([f(rng.choice(i, len(i))) for _ in range(400)], 0); txt.append("%.1f: %+.3f+-%.3f, %+.3f+-%.3f" % (lo, d[0], e[0], d[1], e[1])); bad += [lo] if d[0] > 2*e[0] or d[1] > 2*e[1] else []
    i = np.flatnonzero(k & (v >= 22.5) & (v < 24)); f = lambda j: sl(o[a], j)-sl(o["avg4"], j); e = np.std([f(rng.choice(i, len(i))) for _ in range(400)]); print(f"  {a} minus avg4: scatter change, |bias| change  "+"  ".join(txt)+f" | pull change {f(i):+.3f}+-{e:.3f}"); d1 = [nm for nm, n in (("V", 30471), ("both", 17527)) if ok1[a, nm, n, 1.] and ok1[a, nm, n, 1.5]]
    print(f"  RULE {a}: depth {'PASS '+str(d1) if d1 else 'FAIL'}; colour {'PASS' if not bad and f(i) > -2*e else 'FAIL '+str(bad)}")
