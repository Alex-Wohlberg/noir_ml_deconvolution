"""Four catalogues side by side. args: frames"""
from s11_swap import *
import catlib; SIZES["V"] = (18102, 30471, 48585, 70000); SIZES["both"] = (11796, 17527, 26542, 40000)
S = tuple(int(a) for a in sys.argv[1].split(",")); S0 = (0,)+S
def imp_rival(s): o = table("rival", s); return cat(o, g13(o, V), g13(o, B), g13(o, V), g13(o, B))
sets = {"rival": {s: baseline("rival", s) for s in S0}, "rival improved": {s: imp_rival(s) for s in S0}, "avg4": {s: baseline("avg4", s) for s in S0}, "avg4 improved": {s: improved("avg4", s) for s in S0}}
if __name__ == "__main__":
    T = truth(S); v = T["v"]; R = {"22.5-24": (22.5, 24), "21-22.5": (21, 22.5), "22.5-23": (22.5, 23), "23-23.5": (23, 23.5), "23.5-24": (23.5, 24), "24-24.5": (24, 24.5)}
    for name in ("V", "both"):
        for i, n in enumerate(SIZES[name]):
            for rad in (1., 1.5):
                o = {m: score(c, S, name, n, rad) for m, c in sets.items()}; print(f"\n{name} N={n} {rad}px  completeness 22.5-24: "+"  ".join(f"{m} {100*comp(x, (v >= 22.5) & (v < 24)):.1f}" for m, x in o.items()))
                for a, b in (("avg4 improved", "avg4"), ("rival improved", "rival"), ("avg4", "rival"), ("avg4 improved", "rival"), ("avg4 improved", "rival improved")): print(f"   {a:>14s} - {b:15s}", "  ".join("%s %+5.1f+-%.1f" % (k, *diff(o[a], o[b], (v >= x) & (v < y))) for k, (x, y) in R.items()))
