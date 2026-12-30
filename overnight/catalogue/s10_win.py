"""Which window per filter for ranking and brightness, on the improved detections. Gains over the method's PLAIN catalogue."""
from feats import *
T = truth(DEV); S0 = (0,)+DEV; CFG = (("V", 1), ("both", 1), ("V", 2), ("both", 2))
raw = {"box": lambda o, b: o["s"+b], "1.0": lambda o, b: o["w1.0"+b] if "w1.0"+b in o else o["w1"+b], "1.3": lambda o, b: o["w1.3"+b], "1.7": lambda o, b: o["w1.7"+b]}; NRM = {}
def g(k, m, o, b):   # every window scaled so that bright clean-frame stars keep their 3x3 brightness; otherwise "both" quietly loosens its F435W cut
    if k == "mix": return .5*(g("box", m, o, b)+g("1.3", m, o, b))
    if (k, m, b) not in NRM: c = tab[0]; q = c["s"+b] > 30; NRM[k, m, b] = np.median(c["s"+b][q]/raw[k](c, b)[q])
    return NRM[k, m, b]*raw[k](o, b)
for m in ("avg4", "rival"):
    ref = {"cats": {s: baseline(m, s) for s in S0}}; tab = {s: table(m, s) for s in S0}
    for a, b in (("box", "box"), ("box", "1.0"), ("box", "1.3"), ("box", "mix"), ("mix", "mix"), ("1.0", "1.0"), ("1.3", "1.3"), ("1.7", "1.7")): q = {s: (g(a, m, tab[s], V), g(b, m, tab[s], B)) for s in S0}; line(f"{m} V {a} B {b}", {s: cat(tab[s], *q[s], *q[s]) for s in S0}, ref, T, CFG)

    for k in (.7, .85, 1.2, 1.5): line(f"{m} box, F435W cut x{1/k:.2f}", {s: cat(tab[s], None, k*tab[s]["s"+B]) for s in S0}, ref, T, CFG)
