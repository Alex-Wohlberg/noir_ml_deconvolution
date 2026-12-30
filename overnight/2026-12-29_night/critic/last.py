from lib import *
A = All(); M = {}; R0 = {s: dict(A.n[s]) for s in (0, *FR)}; f = lambda z: "%+.1f+-%.1f" % z; raw = {s: added(s) for s in (0, *FR)}
th = np.sort(merge(A.n[0], raw[0])["sv"])[-48585]; n = A.n[0]; med = np.median((n["b"]-n["v"])[n["sv"] > th])
def dip(p, q, nm):
    d, j = cKDTree(q).query(p); m = d < 3; a = np.arctan2(*(p-q[j])[m].T[::-1]); print(f"{nm:58s} n {m.sum():5d}  +x side {(np.cos(a) > 0).mean():.3f} +- {.5/m.sum()**.5:.3f}   +y side {(np.sin(a) > 0).mean():.3f}")
for tag in ("c3", "e0"):
    a = added(0, tag); L = .7*a["sv"] > th; w = abs(a["b"]-a["v"]-med) > 1
    for lo, hi in ((5, 20), (20, 60), (60, 200), (200, 1e9)): q = n["p"][(n["sv"] >= lo) & (n["sv"] < hi)]; dip(a["p"][L], q, f"{tag} clean, additions near S/N {lo}-{hi:.0f}")
    q = n["p"][n["sv"] > 20]; dip(a["p"][L & w], q, tag+" wild colour, near S/N>20"); dip(a["p"][L & ~w], q, tag+" normal colour, near S/N>20")
dx = []; 
for s in FR:
    t = A.T[s]; a = raw[s]; L = .7*a["sv"] > th; m = t["v"] < 22.5; xy = np.c_[t["x"], t["y"]][m]; d, j = cKDTree(xy).query(a["p"][L]); k = d < 3; dx.append((a["p"][L]-xy[j])[k])
dx = np.concatenate(dx); print("around PLANTED stars V<22.5: n", len(dx), "+x side", (dx[:, 0] > 0).mean().round(3), "+-", round(.5/len(dx)**.5, 3))
def mk(cut, fb): 
    C = {}
    for s in raw: a = raw[s]; k = abs(a["b"]-a["v"]-med) < 1 if cut else a["sv"] > -1; a = {q: z[k] for q, z in a.items()}; C[s] = merge(A.n[s], a); C[s]["sb"][len(A.n[s]["v"]):] = fb(a)
    return C
for nm, C in (("as proposed", mk(False, lambda a: .7*a["sb"])), ("fix: colour cut + F435W rank .7 S/N sqrt(frac)", mk(True, lambda a: .7*a["sb"]*np.sqrt(a["fr"])))):
    print(nm)
    for l in LISTS:
        b, e = run(R0, A.T, *LISTS[l], zp=A.zp), run(C, A.T, *LISTS[l], zp=A.zp); D = lambda m: f(jk(lambda q: comp(e, m & q)-comp(b, m & q), A.cell)); st = run(C, A.T, *LISTS[l], zp=A.zp, mode="strict"); js = np.concatenate(st[2]); isa = np.concatenate([np.where(q >= 0, C[s]["add"][q], False) for s, q in zip(FR, st[2])]); vm = np.concatenate([np.where(q >= 0, C[s]["v"][q], 99) for s, q in zip(FR, st[2])])-A.zp; v0 = C[0]["v"]-A.zp; ex = 0
        for z in np.arange(21, 24.5, .5):
            a = st[3] & (v0 >= z) & (v0 < z+.5); q = (js >= 0) & (vm >= z) & (vm < z+.5)
            if a.sum() and q.sum(): ex += (C[0]["add"][a].mean()-isa[q].mean())*a.sum()
        print(f"  {l}: 22.5-24 {D(A.P)} close {D(A.close)} | 21-25 {D((A.v >= 21) & (A.v < 25))} | 24-25 {D((A.v >= 24) & (A.v < 25))} | additions {int(C[0]['add'][st[3]].sum())}, more than planted stars explain {ex:.0f}", flush=True)
