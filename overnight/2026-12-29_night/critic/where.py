"""Where do the unsupported additions sit? density, patch borders, direction from the bright neighbour; then filters."""
from lib import *
import simscore as Z, evidence as V
A = All(); ad = {s: added(s) for s in (0, *FR)}; M = {s: merge(A.n[s], ad[s]) for s in ad}; o = run(M, A.T, "v", 48585, zp=A.zp, mode="strict"); k0 = o[3]
# 1 density: planted stars weighted by the number of listed real entries in their 256 px cell
js = np.concatenate(o[2]); isa = np.concatenate([np.where(q >= 0, M[s]["add"][q], False) for s, q in zip(FR, o[2])]); vm = np.concatenate([np.where(q >= 0, M[s]["v"][q], 99) for s, q in zip(FR, o[2])])-A.zp; v0 = M[0]["v"]-A.zp; ce = (M[0]["p"][:, 1]//256).astype(int)*8+(M[0]["p"][:, 0]//256).astype(int); ex = 0; t = []
for l in np.arange(21, 24.5, .5):
    a = k0 & (v0 >= l) & (v0 < l+.5); q = (js >= 0) & (vm >= l) & (vm < l+.5); w = np.bincount(ce[a], minlength=64)[A.cell[q]]/np.maximum(np.bincount(A.cell[q], minlength=64)[A.cell[q]], 1); pp = (w*isa[q]).sum()/w.sum(); pr = M[0]["add"][a].mean(); ex += (pr-pp)*a.sum(); t.append(f"{l}: {100*pr:.1f}/{100*pp:.1f}")
print("1 density-weighted planted share: "+"  ".join(t), f"| excess {ex:.0f}")
# 2 patch borders (core 24)
def border(p, nm):
    m = np.c_[(p[:, 0]+.5) % 24, (p[:, 1]+.5) % 24]; e = np.minimum(m, 24-m).min(1); h = np.histogram(e, (0, 1, 2, 3, 6, 12))[0]; ar = np.array([24**2-22**2, 22**2-20**2, 20**2-18**2, 18**2-12**2, 12**2])/24**2; print("2", nm, "additions per area against distance to the patch border 0-1,1-2,2-3,3-6,6-12 px:", (h/ar/len(p)).round(3))
c = np.load(f"{EV}/work/real_c3_0.npz"); border(np.c_[c["x"], c["y"]][c["added"]], "all"); border(M[0]["p"][k0 & M[0]["add"]], "in list")
q = np.c_[c["x"], c["y"]][c["added"]]; pr = cKDTree(q).query_pairs(2.5, output_type="ndarray"); d = np.hypot(*(q[pr[:, 0]]-q[pr[:, 1]]).T); ch = c["chi"][c["added"]]; df = ch[pr[:, 0]] != ch[pr[:, 1]]; print("  pairs of additions closer than 1.5 / 2.5 px, from different patches", (df & (d < 1.5)).sum(), (df & (d < 2.5)).sum(), "same patch", (~df & (d < 1.5)).sum(), (~df & (d < 2.5)).sum())
# 3 direction
im = np.load(Z.W/"desk_field.npy").astype(float); p0, f0 = V.peaks(im); cs = np.load(Z.W/"cat_T3e.npz"); qs = cs["added"] & (.7*cs["f"][:, 1]/881 > 2.57)
def direct(p, n, nm):
    d, j = cKDTree(n).query(p); m = d < 3; a = np.degrees(np.arctan2(*(p-n[j])[m].T[::-1])) % 360; h = np.histogram(a, np.arange(0, 361, 45))[0]; print("3", nm, m.sum(), "within 3 px of S/N>20; by direction, 45 deg steps from +x:", (h/h.mean()).round(2), "+-", round(h.mean()**-.5, 2), "median distance", np.median(d[m]).round(2))
direct(M[0]["p"][k0 & M[0]["add"]], M[0]["p"][~M[0]["add"] & (M[0]["sv"] > 20)], "real"); direct(np.c_[cs["x"], cs["y"]][qs], p0[f0[:, 1]/881 > 20], "sim")
# 4 filters on the additions
R0 = {s: dict(A.n[s]) for s in ad}; f = lambda z: "%+.1f+-%.1f" % z; med = np.median((M[0]["b"]-M[0]["v"])[k0 & ~M[0]["add"]])
def test(nm, keep, fb=lambda a: .7*a["sb"]):
    C = {}
    for s in ad: a = {q: z[keep(s, ad[s])] for q, z in ad[s].items()}; C[s] = merge(A.n[s], a); C[s]["sb"][len(A.n[s]["v"]):] = fb(a)
    t = []
    for n in LISTS: b, e = run(R0, A.T, *LISTS[n], zp=A.zp), run(C, A.T, *LISTS[n], zp=A.zp); D = lambda m: f(jk(lambda q: comp(e, m & q)-comp(b, m & q), A.cell)); t.append(f"{n} {D(A.P)} (1-2 {comp(e, A.P & (A.fr < 3))-comp(b, A.P & (A.fr < 3)):+.1f}, 3-4 {comp(e, A.P & (A.fr > 2))-comp(b, A.P & (A.fr > 2)):+.1f}) add {int(C[0]['add'][e[3]].sum())}")
    print("4", f"{nm:40s}", " | ".join(t), flush=True)
def bright(s, a): # light of the addition over that of the brightest network star within 3 px
    n = A.n[s]; L = cKDTree(n["p"]).query_ball_point(a["p"], 3); return np.array([a["sv"][i]/max([n["sv"][x] for x in l], default=1e-9) for i, l in enumerate(L)])
col = lambda s, a: abs(a["b"]-a["v"]-med) < 1
test("as proposed", lambda s, a: a["sv"] > -1); test("colour within 1 mag of the ridge", col); test("at least 0.15 of the neighbour's light", lambda s, a: bright(s, a) > .15); test("colour and 0.15", lambda s, a: col(s, a) & (bright(s, a) > .15)); test("frac > .15", lambda s, a: a["fr"] > .15)
test("colour; both lists E>5", col, lambda a: np.where(a["E"] > 5, .7*a["sb"], 0)); test("colour; both: .7 S/N sqrt(frac)", col, lambda a: .7*a["sb"]*np.sqrt(a["fr"]))
