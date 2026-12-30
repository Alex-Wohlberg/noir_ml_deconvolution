from lib import *
A = All(); print("planted 22.5-24", A.P.sum(), "close", A.close.sum(), "zp", round(A.zp, 3)); E_ = {s: merge(A.n[s], added(s)) for s in (0, *FR)}
B_ = {s: dict(A.n[s]) for s in (0, *FR)}
f = lambda z: "%+.1f+-%.1f" % z
for r, dm in ((1.5, 1.), (1., 1.), (1.5, .5), (1., .5)):
    for mode in ("greedy", "strict"):
        t = []
        for nm, (how, N) in LISTS.items():
            b, e = run(B_, A.T, how, N, r, dm, A.zp, mode), run(E_, A.T, how, N, r, dm, A.zp, mode); D = lambda m: f(jk(lambda q: comp(e, m & q)-comp(b, m & q), A.cell)); t.append(f"{nm} {comp(b, A.P):.1f}->{comp(e, A.P):.1f} {D(A.P)} close {D(A.close)}")
        print(r, dm, mode, " | ".join(t), flush=True)
# chance: positions shifted, planted stars themselves removed from reach
rng = np.random.default_rng(5)
print("chance hit rate (%) at shifted positions in the PLANTED frames, V5 / V7 lists, 22.5-24")
def shifted(kind):
    o = {}; tr = cKDTree(A.n[0]["p"])
    for s in FR:
        xy = np.c_[A.T[s]["x"], A.T[s]["y"]]
        if kind == "random": a = rng.uniform(0, 2*np.pi, len(xy)); o[s] = np.clip(xy+rng.uniform(8, 12, len(xy))[:, None]*np.c_[np.cos(a), np.sin(a)], 5, 2042)
        else:
            d, j = tr.query(xy); q = A.n[0]["p"][j]; v = xy-q; a = rng.uniform(np.pi/2, 3*np.pi/2, len(xy)); o[s] = np.clip(q+np.c_[v[:, 0]*np.cos(a)-v[:, 1]*np.sin(a), v[:, 0]*np.sin(a)+v[:, 1]*np.cos(a)], 5, 2042)
    return o
for kind in ("random", "rotated about nearest real source"):
    sh = shifted(kind)
    for nm in ("V7", "V5"):
        how, N = LISTS[nm]; b, e = run(B_, A.T, how, N, zp=A.zp, shift=sh), run(E_, A.T, how, N, zp=A.zp, shift=sh)
        print(kind, nm, " ".join(f"{l}: planted frame net {100*b[0][m].mean():.1f} E {100*e[0][m].mean():.1f}, clean frame net {100*b[1][m].mean():.1f} E {100*e[1][m].mean():.1f};" for l, m in (("all", A.P), ("close", A.close))), flush=True)
