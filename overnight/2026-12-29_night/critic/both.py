"""(a) gain by magnitude over the whole range; (b) share of additions among real entries against among recovered planted stars; (c) both-filter loss: cause and fixes."""
from lib import *
A = All(); B_ = {s: dict(A.n[s]) for s in (0, *FR)}; ad = {s: added(s) for s in (0, *FR)}; M = {s: merge(A.n[s], ad[s]) for s in ad}; f = lambda z: "%+.1f+-%.1f" % z; full = (A.v >= 21) & (A.v < 25)
R = {n: (run(B_, A.T, *l, zp=A.zp), run(M, A.T, *l, zp=A.zp)) for n, l in LISTS.items()}
print("(a) gain, greedy one-to-one"); 
for n, (b, e) in R.items(): D = lambda m: f(jk(lambda q: comp(e, m & q)-comp(b, m & q), A.cell)); print(f"{n}: 22.5-24 {D(A.P)} | 21-25 {D(full)} | 22.5-25 {D((A.v >= 22.5) & full)} | half mags 21..25: "+" ".join(D((A.v >= l) & (A.v < l+.5)) for l in np.arange(21, 25, .5)))
print("\n(b) share of additions: real clean list / recovered planted stars (not already matched on the clean frame) -> excess entries")
for n, (how, N) in LISTS.items():
    h, c, js, k0, th = R[n][1]; tot = err = 0; t = []
    j = np.concatenate(js); isadd = np.concatenate([np.where(q >= 0, M[s]["add"][q], False) for s, q in zip(FR, js)]); ok = (j >= 0) & (c == 0); vm = np.concatenate([np.where(q >= 0, M[s]["v"][q], 99) for s, q in zip(FR, js)])-A.zp; v0 = M[0]["v"]-A.zp
    for l in np.arange(21, 25, .5):
        a = k0 & (v0 >= l) & (v0 < l+.5); q = ok & (vm >= l) & (vm < l+.5)
        if a.sum() < 50 or q.sum() < 30: continue
        pr, pp = M[0]["add"][a].mean(), isadd[q].mean(); ex = (pr-pp)*a.sum(); tot += ex; err += pp*(1-pp)/q.sum()*a.sum()**2; t.append(f"{l}: {100*pr:.1f}/{100*pp:.1f}% (n {a.sum()}, {q.sum()})")
    print(n, "additions", int(M[0]["add"][k0].sum()), "| "+"  ".join(t), f"| excess {tot:.0f} +- {err**.5:.0f}")
print("\n(c) both-filter lists. What enters and what is lost")
for n in ("VB7", "VB5"):
    b, e = R[n]; how = "vb"; k = e[3]; a = M[0]["add"] & k; print(n, "additions in list", a.sum(), "threshold", b[4].round(2), "->", e[4].round(2), "limited by F435W", (M[0]["sb"][a] < M[0]["sv"][a]).mean().round(2)); lost = (b[0] == 1) & (e[0] == 0) & A.P; won = (b[0] == 0) & (e[0] == 1) & A.P; r = 0
    for s, jb in zip(FR, b[2]):
        l = lost[A.fr == s]; r += (rk(B_[s], how)[jb[l]] < e[4]).sum()
    print("   planted 22.5-24 lost", lost.sum(), "of these pushed out by the higher threshold", r, "| won", won.sum(), "| hits by an added entry", sum(int(M[s]["add"][q[(q >= 0) & A.P[A.fr == s]]].sum()) for s, q in zip(FR, e[2])))
def variant(nm, fn):
    C = {s: fn(s) for s in ad}; t = []
    for n in LISTS: b = R[n][0]; e = run(C, A.T, *LISTS[n], zp=A.zp); D = lambda m: f(jk(lambda q: comp(e, m & q)-comp(b, m & q), A.cell)); t.append(f"{n} {D(A.P)} close {D(A.close)} add {int(C[0]['add'][e[3]].sum())}")
    print(f"{nm:42s} "+" | ".join(t), flush=True)
def cut(s, qv=.7, qb=.7, fn=None):
    a = dict(ad[s]); m = merge(A.n[s], a, qv, qb)
    if fn is not None: n = len(A.n[s]["v"]); m["sb"][n:] = fn(a)
    return m
print("\nfixes (F555W rank unchanged)")
variant("as proposed (.7, .7)", lambda s: cut(s))
for q in (.5, .35, .2): variant(f"F435W rank factor {q}", lambda s: cut(s, .7, q))
variant("F435W rank = .7 S/N x sqrt(frac)", lambda s: cut(s, fn=lambda a: .7*a["sb"]*np.sqrt(a["fr"])))
variant("F435W rank = S/N x sqrt(frac)", lambda s: cut(s, fn=lambda a: a["sb"]*np.sqrt(a["fr"])))
variant("both-filter only if E > 5", lambda s: cut(s, fn=lambda a: np.where(a["E"] > 5, .7*a["sb"], 0)))
variant("no additions in both-filter lists", lambda s: cut(s, fn=lambda a: 0*a["sb"]))
