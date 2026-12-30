"""dev.py fit GROUP [COND ...] | table GROUP... | tune GROUP      development of G + Method E, simulated fields with their own seeds only. ge_tune: settings are chosen here. ge_dev: scored with the chosen setting only.
WORKERS=2. Fits are cached in cache/GROUP/."""
import multiprocessing, time; from concurrent.futures import ProcessPoolExecutor; from common import *
GROUPS = dict(ge_tune=300_000, ge_dev=400_000, ge_dev2=500_000, final=800_000); SETS0 = VS.sets; DEV = {"dev0.85": .85, "dev1.0": 1., "dev1.2": 1.2}
STEP = 1                                                                                    # fit every STEP-th patch only (rehearsal of final.py)
ARMS = {"G+E": ("G", dict(), dict()), "blind+E": ("blind", dict(m32=True), dict(m32=True)), "blind+E(right)": ("blind", dict(m32=True), dict()), "G+E x0.97": ("G", dict(size=.97), dict(size=.97)), "G+E x1.03": ("G", dict(size=1.03), dict(size=1.03))}      # network, what it is told, what Method E is told
SET = dict(q=.7, u=1., E=3.)                                                                # ranking of the added stars, chosen on ge_tune (tuning.txt)
def use(group):
    """variable/score.py pointed at other field seeds and its own cache"""
    VS.OUT = HERE/"cache"/group; VS.OUT.mkdir(parents=True, exist_ok=True); VS.VarField = lambda patch, pad, seed: VarField(patch=patch, pad=pad, seed=seed+GROUPS[group]); VS.sets = SETS0 if group == "final" else lambda: {k: nominal(s) for k, s in DEV.items()}
true_unit = lambda c: float(Batch([VS.sets()[c]], 64).one[0, V])*UNIT                         # counts per S/N 1, project scale, F555W
def network(a): return VS.load(a)
def fit(j, net=network):
    """one arm on the four fields of one condition: network image -> peaks -> unresolved light measured from the four images -> Method E"""
    group, c, arm, tag = j; use(group); f = VS.OUT/f"{tag}{c}_{arm}.npz"
    if f.exists(): return
    t0 = time.time(); a, kn, ke = ARMS[arm]; q = VS.sets()[c]; n = net(a); T = VS.truth(c); I = [t["o"].astype(np.float32) for t in T]; P = [peaks(netimage(n, o, told(q, **kn), a), 136) for o in I]; m = model(told(q, **ke)); m = evi.estimate([(o, *p) for o, p in zip(I, P)], m); t1 = time.time(); D = dict(V=m.V, rho=m.rho)
    for i, (o, p) in enumerate(zip(I, P)): D |= {f"{k}_{i}": v for k, v in evi.catalogue(o, p, m, cells=[(a, b) for a in range(0, VS.P, evi.OPT['core']) for b in range(0, VS.P, evi.OPT['core'])][::STEP]).items()} | {f"p_{i}": p[0], f"l_{i}": p[1]}
    np.savez(str(f)+".tmp.npz", **D); os.replace(str(f)+".tmp.npz", f); print(f"{group} {c} {arm}: unresolved light V {m.V.round(0)}, correlation {m.rho:.3f} ({t1-t0:.0f} s); four fields {time.time()-t1:.0f} s, added {[int(D[f'added_{i}'].sum()) for i in range(4)]}", flush=True)
def lists(group, c, arm, tag="", **s):
    """final lists of an arm on the inner 512 px, true S/N units: p, f, rank, added. s: ranking; none=True gives the network's own list"""
    use(group); z = np.load(VS.OUT/f"{tag}{c}_{arm}.npz"); m = model(told(VS.sets()[c], **ARMS[arm][2])).set(z["V"], z["rho"]); u = true_unit(c); L = []
    for i in range(VS.NF):
        p, f = z[f"p_{i}"], z[f"l_{i}"]
        if s.get("none"): r, a = f/m.SD, np.zeros(len(p), bool)
        else: p, f, r, a = merge(p, f, {k: z[f"{k}_{i}"] for k in ("x", "y", "f", "E", "sig", "added", "src")}, m, **s)
        p = p-VS.MG; g = ((p >= -.5) & (p < 511.5)).all(1) & (f[:, 1] > 0); L.append(dict(p=p[g], f=f[g, 1]/u, rank=r[g, 1]*m.SD[1]/u, added=a[g]))
    return L
def measure(T, l, N, z=None):
    """variable/score.py's measure, for lists that may carry their own rank; adds the accounting of false and faint entries. N: list length"""
    l = [{"rank": c["f"], "added": np.zeros(len(c["f"]), bool), **c} for c in l]; f = np.concatenate([t["f"] for t in T]); z = VS.zero(l, T) if z is None else z; g = (f >= 4) & (f < 16); cells = np.concatenate([16*i+(np.clip(t["p"][:, 1]+.5, 0, 511)//128).astype(int)*4+(np.clip(t["p"][:, 0]+.5, 0, 511)//128).astype(int) for i, t in enumerate(T)])
    cut = np.sort(np.concatenate([c["rank"] for c in l]))[-min(N, sum(len(c["f"]) for c in l))]; h, ch, e = [], [], []; used = empty = add = addfalse = n = 0
    for c, t in zip(l, T):
        k = c["rank"] >= cut; q = dict(p=c["p"][k], f=c["f"][k]/z); w = VS.match(q, t["p"], t["f"]); h.append(w >= 0); ch.append(VS.match(q, (t["p"]+.5+[7, 5]) % 512-.5, t["f"]) >= 0); e.append(np.where(w >= 0, -2.5*np.log10(np.clip(q["f"][w]*z, 1e-9, None)/t["f"]), np.nan)); hit = np.zeros(k.sum(), bool); hit[w[w >= 0]] = True; ad = c["added"][k]
        d, _ = VS.cKDTree(t["p"][t["f"] > 1]).query(q["p"]); n += len(hit); used += hit.sum(); empty += (d > 1.5).sum(); add += ad.sum(); addfalse += (ad & ~hit).sum()
    o = [np.concatenate(x) for x in (h, ch, e)]; b = np.isfinite(o[2]) & (f >= 20) & (f < 100); co = lambda lo, hi: VS.sums(o, (f >= lo) & (f < hi), cells); return dict(q=VS.sums(o, g, cells), bins={k: co(*k) for k in ((1.5, 4), (4, 6), (6, 9), (9, 16), (16, 1e9), (1.5, 1e9))}, bias=float(np.median(o[2][b])) if b.any() else np.nan, n=n, false=n-used, empty=int(empty), added=int(add), addfalse=int(addfalse), z=z, stars=int(g.sum()))
def comps(q):
    """variable/score.py's comps for one or more independent groups of 64 cells"""
    D = [VS.DRAW if b == 0 else np.vstack([VS.DRAW[:1], VS.DRAW[1:][np.random.default_rng(b).permutation(2000)]]) for b in range(q.shape[1]//64)]; h, c, n = (sum(d@q[k, 64*b:64*b+64] for b, d in enumerate(D)) for k in range(3)); return 100*(h-c)/(n-c)
val = lambda q: (lambda v: (v[0], v[1:].std()))(comps(q)); sh = lambda d: f"{d[0]:+.2f} +- {d[1]:.2f}"; dif = lambda a, b: (lambda d: (d[0], d[1:].std()))(comps(a)-comps(b))
def line(m, r): v = val(r["q"]); return f"  {m:18s} {v[0]:5.1f} +- {v[1]:.1f}   listed {r['n']}, no true star {r['false']} ({100*r['false']/r['n']:.1f}%), nothing above S/N 1 near {r['empty']}, added {r['added']} of which no true star {r['addfalse']} | S/N 1.5-4 {val(r['bins'][1.5, 4])[0]:.1f}, 4-6 {val(r['bins'][4, 6])[0]:.1f}, 6-9 {val(r['bins'][6, 9])[0]:.1f}, 9-16 {val(r['bins'][9, 16])[0]:.1f}, all above 1.5 {val(r['bins'][1.5, 1e9])[0]:.1f} | brightness error {r['bias']:+.3f} mag"
def tune(group, grid):
    print("Settings of the ranking (q factor, u power of the error ratio, E least evidence), all tried on", group, "| gain over G's own list, S/N 4-16; S/N 1.5-4; no-true-star entries")
    for s in grid:
        t = []
        for c in DEV:
            use(group); T = VS.truth(c); N = VS.lengths(c, T)[2]
            for n in (5, 7): a, b = measure(T, lists(group, c, "G+E", **s), N[n]), measure(T, lists(group, c, "G+E", none=True), N[n]); t.append(f"{c} S/N {n}: {sh(dif(a['q'], b['q']))}; {sh(dif(a['bins'][1.5, 4], b['bins'][1.5, 4]))}; {b['false']}->{a['false']}")
        print(s, " | ".join(t), flush=True)
def table(groups):
    print("setting", SET, "groups", groups)
    for c in DEV:
        for s in (5, 7):
            X = {}
            for group in groups:
                use(group); T = VS.truth(c); N = VS.lengths(c, T)[2][s]; X.setdefault("LR", []).append(measure(T, [VS.listed(t["rl"]) for t in T], N)); [X.setdefault(a, []).append(measure(T, lists(group, c, k, **o), N)) for a, k, o in (("G", "G+E", dict(none=True)), ("G+E", "G+E", SET), ("blind", "blind+E", dict(none=True)), ("blind+E", "blind+E", SET), ("blind+E(right)", "blind+E(right)", SET), ("G+E x0.97", "G+E x0.97", SET), ("G+E x1.03", "G+E x1.03", SET), ("G x0.97", "G+E x0.97", dict(none=True)), ("G x1.03", "G+E x1.03", dict(none=True))) if (VS.OUT/f"{c}_{k}.npz").exists()]
            Y = {k: {**{z: sum(r[z] for r in v) for z in ("q", "n", "false", "empty", "added", "addfalse")}, "bins": {b: np.concatenate([r["bins"][b] for r in v], 1) for b in v[0]["bins"]}, "bias": np.mean([r["bias"] for r in v]), "q": np.concatenate([r["q"] for r in v], 1)} for k, v in X.items()}; print(f"\n{c}, S/N {s} list"); [print(line(k, r)) for k, r in Y.items()]
            for a, b in (("G+E", "G"), ("G+E", "LR"), ("G+E", "blind"), ("G+E", "blind+E"), ("G+E", "blind+E(right)"), ("blind+E(right)", "blind+E"), ("blind+E", "blind"), ("G", "blind"), ("G+E", "G+E x0.97"), ("G+E", "G+E x1.03")):
                if a in Y and b in Y: print(f"    {a} - {b}: {sh(dif(Y[a]['q'], Y[b]['q']))}   S/N 1.5-4 {sh(dif(Y[a]['bins'][1.5, 4], Y[b]['bins'][1.5, 4]))}   all above 1.5 {sh(dif(Y[a]['bins'][1.5, 1e9], Y[b]['bins'][1.5, 1e9]))}")
def makefield(j): use(j[0]); VS.field(*j[1:])
def run(group, conds, arms, workers=int(os.environ.get("WORKERS", 2))):
    with ProcessPoolExecutor(workers, multiprocessing.get_context("fork")) as ex: list(ex.map(makefield, [(group, c, i) for c in conds for i in range(VS.NF)])); list(ex.map(fit, [(group, c, a, "") for a in arms for c in conds]))
if __name__ == "__main__":
    if sys.argv[1] == "fit": a = [x for x in sys.argv[3:] if x in ARMS]; run(sys.argv[2], [x for x in sys.argv[3:] if x in DEV] or list(DEV), a or list(ARMS)); print("FITS READY")
    elif sys.argv[1] == "tune": tune(sys.argv[2], eval(sys.argv[3]))
    elif sys.argv[1] == "table": table(sys.argv[2:])
