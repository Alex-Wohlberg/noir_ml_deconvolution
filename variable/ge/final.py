"""
final.py check | prepare | rehearse | score [sim|real]        the ONE final look at design 3: network G followed by the evidence fit (Method E, evi.py), "G+E"
 check     frozen rules unchanged; new fields with Lucy-Richardson (cached); known answers; this folder's scorers equal the frozen ones on lists without a rank. No network
 prepare   Lucy-Richardson in F435W on the degraded real frames 0, 111-114, needed only for the both-filter lists. No network
 rehearse  runs `score` itself, both parts, with stand-in CHECKPOINTS (hand-made weights that pass on the network's sharpened input map); no trained network is opened. Small subset of the fitting (see SUB)
 score     the result, written to look/final_sim.txt and look/final_real.txt; refuses if these exist, if a checkpoint is incomplete or not the frozen one, or if rules or method changed
Rules, unchanged: variable/RULES.md 1-5 with G+E in the place of G on NEW field seeds (890001-890004), S/N 5 list deciding; P2 of GOALS.md with G+E in the place of G on realpsf's cached frames 0, 111-114.
Reported next to them, deciding nothing: specialist+E told its PSF, blind+E told M32's PSF, G alone, both-filter lists. One setting for everything: evi.OPT and dev.SET.
WORKERS=n: processes (default 2, about 1 GB each). Fits are cached per arm, so an interrupted look can be started again.
"""
from dev import *
import dev as D; F = R.SCORED; ARMS.update({"s075+E": ("s075", dict(), dict()), "s130+E": ("s130", dict(), dict())}); WORKERS = int(os.environ.get("WORKERS", 2)); REH = os.environ.get("GE_STANDIN") == "yes"; LOOK = HERE/("work/rehearsal" if REH else "look"); TAG = "standin_" if REH else ""
FROZEN = HERE/"FROZEN.sha256"; PARTS = 8; SUB = 12                                           # a real frame is fitted in PARTS strips; in the rehearsal only every SUB-th patch is fitted
if REH: VS.H = HERE/"work/standin"; D.STEP = SUB
def standins():
    """checkpoints in the trained ones' format: silu(h)-silu(-h) = h, so the network returns its sharpened input maps (3 and 6), an inverse filter with the PSF it is told"""
    (HERE/"work/standin/nets").mkdir(parents=True, exist_ok=True)
    for a, k in VS.STEPS.items():
        n = Net(a == "G"); w = n.state_dict(); [w[x].zero_() for x in w if x.startswith(("head", "m.", "tail"))]
        for b, c in ((0, 2), (1, 5)): w["head.weight"][2*b, c, 1, 1], w["head.weight"][2*b+1, c, 1, 1] = 1., -1.; w["tail.weight"][b, 2*b, 1, 1], w["tail.weight"][b, 2*b+1, 1, 1] = 1., -1.
        torch.save(dict(e=w, k=k, arm=a), HERE/f"work/standin/nets/{a}_1.pt")
def intact(method=True):
    for d, f in ((HERE.parent, "RULES.sha256"), (NIGHT, "GOALS.sha256"), (NIGHT, "realpsf/FROZEN.sha256"))+(((HERE, "FROZEN.sha256"),) if method else ()):
        for l in (d/f).read_text().splitlines(): h, p = l.split(maxsplit=1); q = next(x for x in (d/p, MY/p) if x.exists()); print(f"{'unchanged' if sha(q) == h else 'CHANGED  '} {p}", flush=True); assert sha(q) == h, p
# ---------------- RULES.md 1-5 ----------------
SIM = [(a, c) for c in VS.CONDS[:6] for a in ("G+E", "blind+E")]+[("s075+E", "s075"), ("s130+E", "s130"), ("G+E x0.97", "m32"), ("G+E x1.03", "m32"), ("G+E", "m32off")]
def fitjob(j): torch.set_num_threads(1); fit(("final", j[1], j[0], TAG))
def netjob(j):
    """lists of the networks alone, by variable/score.py itself"""
    a, c = j; use("final"); T = VS.truth(c); return j, (VS.run_old(a, T) if a in VS.OLD and not REH else VS.run("blind" if a in VS.OLD else a, VS.load("blind" if a in VS.OLD else a), c, T))
def pool(): return ProcessPoolExecutor(WORKERS, multiprocessing.get_context("fork"))
def sim():
    use("final"); C = VS.CONDS; run_fields(); nets = [(a, c) for c in C[:6] for a in ("G", "blind")]+[("s075", "s075"), ("s130", "s130")]+[(a, c) for a in VS.OLD for c in ("m32", "m32off")]
    with pool() as ex: list(ex.map(fitjob, SIM)); L = dict(ex.map(netjob, nets))
    X = {}
    for c in C:
        T = VS.truth(c); N = VS.lengths(c, T)[2]; M = {"LR": VS.listed_rl(c, T), **{a: l for (a, k), l in L.items() if k == c}, **{a: lists("final", c, a, TAG, **SET) for a, k in SIM if k == c}}
        for s in (5, 7):
            print(f"\n{c}: list of {N[s]} (LR above S/N {s})")
            for a, l in M.items(): X[c, s, a] = r = measure(T, l, N[s]); print(line(a, r))
    def d(c, s, a, b): v = comps(X[c, s, a]["q"])-np.mean([comps(X[c, s, k]["q"]) for k in (b if isinstance(b, tuple) else (b,))], 0); return v[0], v[1:].std()
    for s in (5, 7):
        print(f"\n==== {'RULES 1-5' if s == 5 else 'same comparisons, second list'} (S/N {s} list), points"); ok = {}; Z = ("s075", "s130"); G = "G+E"
        sp = {c: d(c, s, G, c) for c in Z}; bl = {c: d(c, s, G, "blind") for c in Z}; old = d("m32", s, G, VS.OLD); off = d("m32off", s, G, VS.OLD); bias = {c: X[c, s, G]["bias"]-X[c, s, c]["bias"] for c in Z}; wr = {t: d("m32", s, G, f"G+E x{t}") for t in (.97, 1.03)}
        ok[1] = all(v[0] >= -1 for v in sp.values()); ok[2] = all(v[0] >= 3 and v[0] > 2*v[1] for v in bl.values()); ok[3] = old[0] >= -1; ok[4] = all(abs(b) <= .03 for b in bias.values()); ok[5] = all(v[0] < 1.5 for v in wr.values()); al = lambda a, b: {c: sh(d(c, s, a, b)) for c in C[:6]}
        print("1 G+E - specialist   ", {c: sh(v) for c, v in sp.items()}, ok[1]); print("2 G+E - blind        ", {c: sh(v) for c, v in bl.items()}, ok[2]); print("3 G+E - existing nets", sh(old), ok[3], " (with the filter offset those networks know:", sh(off)+")"); print("4 brightness error, G+E minus specialist, mag", {c: f"{b:+.3f}" for c, b in bias.items()}, ok[4]); print("5 loss when told a wrong PSF", {t: sh(v) for t, v in wr.items()}, ok[5])
        print("  reported: G+E - specialist+E told its PSF", {c: sh(d(c, s, G, c+"+E")) for c in Z}); [print(f"            {a} - {b}", al(a, b)) for a, b in ((G, "blind+E"), (G, "blind"), (G, "G"), (G, "LR"), ("blind+E", "blind"))]
        if s == 5: print("VERDICT rules 1-5"+(" (REHEARSAL, means nothing)" if REH else "")+":", "PASS" if all(ok.values()) else "STOP the idea" if all(v[0] < 1 for v in bl.values()) else "NOT PASSED, failed: "+", ".join(str(k) for k, v in ok.items() if not v))
def run_fields():
    with pool() as ex: list(ex.map(makefield, [("final", c, i) for c in VS.CONDS for i in range(VS.NF)]))
# ---------------- P2 ----------------
RARMS = {"G+E": ("G", dict()), "blind+E": ("blind", dict(m32=True))}; OFFB = [R.L.TGT[b]-R.L.A[b]*R.L.MED[b] for b in R.BANDS]; ONE2 = {s: np.array([float(Batch([nominal(s)], 64).one[0, b])*evi.UNITS[b] for b in (0, 1)]) for s in R.SIZES}      # counts per S/N 1, both filters
def rl_blue(j):
    f, s = j; o = HERE/f"cache/real/rl435_{f}_{s}.npy"; assert f in (0, *F)
    if not o.exists(): o.parent.mkdir(parents=True, exist_ok=True); x = (R.degraded(f, s)[0].astype(np.float64)-OFFB[0])/S.SCALE[0]; R.save(o, (R.L.rl(np.pad(x, 32, mode="reflect"), warp(m32_psf(0), s), VS.RL)[32:-32, 32:-32]*S.SCALE[0]).astype(np.float32)); print(o.name, flush=True)
@torch.no_grad()
def net_image(a, f, s, batch=4, w=160, c=96, reach=17):
    """realpsf.net_image for both filters, in counts"""
    n = VS.load(a); W = R.W; m = (w-c)//2; k = -(-W//c); x = torch.from_numpy(np.pad(R.degraded(f, s), ((0, 0), (m, m+k*c-W), (m, m+k*c-W)), mode="reflect")); o = np.zeros((2, k*c, k*c), np.float32); ij = [(i*c, j*c) for i in range(k) for j in range(k)]; B = told_batch(a, Batch([nominal(s)], w+32), Batch([nominal()], w+32)); e = np.s_[:, :, m-reach:m+c+reach, m-reach:m+c+reach]
    for q in (ij[i:i+batch] for i in range(0, len(ij), batch)):
        t = B.pick(torch.zeros(len(q), dtype=torch.long)); a_, d = inputs(torch.stack([x[:, i:i+w, j:j+w] for i, j in q]), t); z = flux(n(a_[e].contiguous(memory_format=torch.channels_last), d))[:, :, reach:reach+c, reach:reach+c]*t.one[:, :, None, None]
        for (i, j), y in zip(q, z): o[:, i:i+c, j:j+c] = y
    return o[:, :W, :W]
rfile = lambda *k: HERE/f"cache/real/{TAG}{'_'.join(map(str, k))}.npz"
def put(f, **k): f.parent.mkdir(parents=True, exist_ok=True); np.savez(str(f)+".tmp.npz", **k); os.replace(str(f)+".tmp.npz", f)
def realnet(j):
    a, f, s = j; o = rfile("net", a, f, s); assert f in (0, *F)
    if o.exists(): return
    im = net_image(a, f, s); p, l = peaks(im, 128); g = R.net_image(VS.load(a), a, f, s) if REH and f == 0 else R.image(a, f, s, False) if not REH else None; u = ONE2[s][V]
    if g is not None: assert abs(im[V]/u-g).max() < 1e-3*abs(g).max(), "not the frozen network image"
    put(o, p=p, l=l)
def realmodel(j):
    """the unresolved light of an image set: measured once per PSF size and arm on the clean frame"""
    arm, s = j; o = rfile("model", arm, s); a, k = RARMS[arm]
    if not o.exists(): z = np.load(rfile("net", a, 0, s)); m = evi.estimate([(R.degraded(0, s), z["p"], z["l"])], model(told(nominal(s), **k))); put(o, V=m.V, rho=m.rho); print(f"{arm} at {s}: unresolved light V {m.V.round(0)}, correlation {m.rho:.3f}", flush=True)
def rmodel(arm, s): z = np.load(rfile("model", arm, s)); return model(told(nominal(s), **RARMS[arm][1])).set(z["V"], z["rho"])
def realfit(j):
    arm, f, s, k = j; o = rfile("fit", arm, f, s, k)
    if o.exists(): return
    z = np.load(rfile("net", RARMS[arm][0], f, s)); C = [(i, q) for i in range(0, R.W, evi.OPT["core"]) for q in range(0, R.W, evi.OPT["core"])]; C = C[k*len(C)//PARTS:(k+1)*len(C)//PARTS]; put(o, q=evi.catalogue(R.degraded(f, s), (z["p"], z["l"]), rmodel(arm, s), cells=C[::SUB] if REH else C, raw=True))
def reallist(m, f, s):
    """-> p, f and rank (n, 2) in S/N, added; F435W, F555W"""
    u = ONE2[s]
    if m == "LR": p, l = peaks(np.stack([np.load(HERE/f"cache/real/rl435_{f}_{s}.npy"), R.rl_image(f, s)]), 128); r, a = l/u, np.zeros(len(p), bool)
    else:
        z = np.load(rfile("net", m.split("+")[0], f, s)); p, l = z["p"], z["l"]; r, a = l/u, np.zeros(len(p), bool)
        if "+" in m: t = rmodel(m, s); p, l, r, a = merge(p, l, evi.finish(np.concatenate([np.load(rfile("fit", m, f, s, k))["q"] for k in range(PARTS)])), t, **SET); r = r*t.SD/u
    g = ((p >= R.EDGE) & (p < R.W-R.EDGE)).all(1) & (l[:, 1] > 0); return dict(p=p[g], f=l[g]/u, rank=r[g], added=a[g])
def evaluate(c0, C, T, N, how, z):
    """realpsf.evaluate with a separate rank. how: v = F555W, vb = the smaller S/N of the two filters. Brightness is checked in F555W"""
    rk = lambda c: c["rank"][:, 1] if how == "v" else np.minimum(c["rank"][:, 0]/z[0], c["rank"][:, 1]/z[1]); cut = np.sort(rk(c0))[-min(N, len(c0["f"]))]; keep = lambda c: (lambda k: dict(p=c["p"][k], f=c["f"][k, 1]/z[1], a=c["added"][k]))(rk(c) >= cut); base = keep(c0); h, ch, e, n = [], [], [], []
    for c, t in zip(C, T): q = keep(c); m = VS.match(q, t["p"], t["f"]); h.append(m >= 0); ch.append(VS.match(base, t["p"], t["f"]) >= 0); n.append(len(q["f"])); e.append(np.where(m >= 0, -2.5*np.log10(np.clip(q["f"][m]*z[1], 1e-9, None)/t["f"]), np.nan))
    return np.concatenate(h), np.concatenate(ch), np.concatenate(e), len(base["f"]), n, int(base["a"].sum())
def planted(f, s): t = R.planted(f, s); z = np.load(R.PF/f"ast{f}_stars.npz"); return {**t, "f2": np.c_[z["fb"]*R.L.A[R.BANDS[0]], z["fv"]*R.L.A[R.BANDS[1]]]/ONE2[s]}
def zeros(C, T):
    """light scale of a method in both filters, from planted stars above S/N 25 in F555W"""
    r = [[], []]
    for c, t in zip(C, T):
        g = t["f"] > 25; d, j = VS.cKDTree(c["p"]).query(t["p"][g]); k = d < 1
        for b in (0, 1): q = t["f2"][g][k, b]; w = q > 5; r[b].append(c["f"][j[k], b][w]/q[w])
    return [float(np.median(np.concatenate(x))) for x in r]
def real():
    fr = (0, *F); M = ("LR", "G+E", "G", "blind", "blind+E"); miss = [(f, s) for f in fr for s in R.SIZES if not (HERE/f"cache/real/rl435_{f}_{s}.npy").exists()]; assert not miss, f"run `prepare` first: {miss}"
    with pool() as ex: list(ex.map(realnet, [(a, f, s) for a in ("G", "blind") for s in R.SIZES for f in fr])); list(ex.map(realmodel, [(a, s) for a in RARMS for s in R.SIZES])); list(ex.map(realfit, [(a, f, s, k) for a in RARMS for s in R.SIZES for f in fr for k in range(PARTS)]))
    D_ = {}
    for s in R.SIZES:
        T = [planted(f, s) for f in F]; f = np.concatenate([t["f"] for t in T]); g = (f >= 4) & (f < 16); cells = R.cell_of(T); C = {(m, k): reallist(m, k, s) for m in M for k in fr}; z = {m: zeros([C[m, k] for k in F], T) for m in M}; print(f"\n######## PSF {s} times as wide. {len(f)} planted stars, {g.sum()} of true S/N 4-16")
        for how, n5 in (("v", 5), ("v", 7), ("vb", 5), ("vb", 7)):
            c = C["LR", 0]; N = int(((c["f"][:, 1]/z["LR"][1] if how == "v" else (c["f"]/z["LR"]).min(1)) >= n5).sum()); print(f"\n{'F555W' if how == 'v' else 'both filters'}, list of {N} on the clean frame (LR above S/N {n5}){'' if (how, n5) == ('v', 5) else ', reported only'}")
            for m in M:
                o = evaluate(C[m, 0], [C[m, k] for k in F], T, N, how, z[m]); D_[s, how, n5, m] = v = VS.comps(VS.sums(o, g, cells)); b = np.isfinite(o[2]) & (f >= 20) & (f < 100); B = [VS.comp(o, ((f >= a) & (f < e))*1.) for a, e in ((1.5, 4), (4, 6), (6, 9), (9, 16))]
                print(f"  {m:8s} complete {v[0]:5.1f} +- {v[1:].std():.1f}  chance {100*o[1][g].mean():4.1f} | S/N 1.5-4 {B[0]:.1f}, 4-6 {B[1]:.1f}, 6-9 {B[2]:.1f}, 9-16 {B[3]:.1f} | listed clean {o[3]}, of these added {o[5]}, planted frames {np.mean([a-o[3] for a in o[4]]):+.0f} each, planted found {o[0].sum()/len(F):.0f} of {len(f)/len(F):.0f} | light scale {z[m][0]:.3f} {z[m][1]:.3f}, brightness error S/N 20-100 {np.median(o[2][b]) if b.any() else np.nan:+.3f} mag")
            print("  differences: "+"   ".join(f"{a} - {b} {sh((lambda d: (d[0], d[1:].std()))(D_[s, how, n5, a]-D_[s, how, n5, b]))}" for a, b in (("G+E", "LR"), ("G+E", "blind"), ("G+E", "blind+E"), ("G+E", "G"), ("G", "blind"))))
    d = lambda s, b: (lambda v: (v[0], v[1:].std()))(D_[s, "v", 5, "G+E"]-D_[s, "v", 5, b]); ok = lambda v: v[0] >= 2 and v[0] > 2*v[1]; Q = [(f"G+E - LR at {s}", d(s, "LR")) for s in R.SIZES]+[("G+E - blind at 1.3", d(1.3, "blind"))]
    print("\nP2 rules (F555W, S/N 5 list; each at least +2.0 points and above 2 sigma)"); [print(f"  {'yes' if ok(v) else 'NO '}  {n} {sh(v)}") for n, v in Q]; print("VERDICT P2"+(" (REHEARSAL, means nothing)" if REH else "")+":", "PASS" if all(ok(v) for _, v in Q) else "FAIL")
def check():
    use("final"); run_fields(); bad = 0
    for f in (VS.check, R.check):
        try: f()
        except SystemExit as e: bad += bool(e.code)
    for c in ("s075", "m32"):
        use("final"); T = VS.truth(c); l, z, N = VS.lengths(c, T); a, b = measure(T, l, N[5]), VS.measure((c, "LR", None))[c, 5, "LR"]; k = np.array_equal(a["q"], b["q"]) and a["bias"] == b["bias"]; bad += not k; print(f"{'PASS' if k else 'FAIL'} {c}: measure equals variable/score.py's on a list without a rank")
    p, l = peaks(np.stack([T[0]["rl"]]*2), 136); q = VS.listed(T[0]["rl"]); p = p-VS.MG; g = ((p >= -.5) & (p < 511.5)).all(1); k = np.allclose(p[g], q["p"]) and np.allclose(l[g, 1], q["f"]); bad += not k; print(f"{'PASS' if k else 'FAIL'} peaks equals variable/score.py's listed on the inner field")
    if (HERE/"cache/real/rl435_0_1.3.npy").exists():
        for s in R.SIZES:
            T = [planted(f, s) for f in F]; A = [reallist("LR", f, s) for f in (0, *F)]; z = zeros(A[1:], T); old = [R.listed(R.rl_image(f, s)/(R.ONE[s]*UNIT)) for f in (0, *F)]; z0 = VS.zero(old[1:], T); N = int((old[0]["f"]/z0 >= 5).sum()); a, b = evaluate(A[0], A[1:], T, N, "v", z), R.evaluate(old[0], old[1:], T, R.threshold(old[0], N), z0); k = np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]); bad += not k; print(f"{'PASS' if k else 'FAIL'} size {s}: real-frame scorer equals realpsf.py's for LR, list {N}")
    print("ALL PASS" if not bad else "SOMETHING FAILED"); sys.exit(bad)
def score(parts):
    assert REH or not any((LOOK/f"final_{p}.txt").exists() for p in parts), "the look has been taken"; LOOK.mkdir(parents=True, exist_ok=True); [VS.load(a) for a in VS.STEPS]; assert (HERE/"work/standin" in VS.H.parents or VS.H == HERE/"work/standin") == REH
    for p in parts:
        out = LOOK/f"final_{p}.txt"
        with open(str(out)+".part", "w") as h, contextlib.redirect_stdout(h): print("STAND-IN CHECKPOINTS, the numbers mean nothing" if REH else "THE LOOK", {a: sha(VS.H/f"nets/{a}_1.pt")[:16] for a in VS.STEPS}, "setting", evi.OPT, SET, flush=True); dict(sim=sim, real=real)[p]()
        Path(str(out)+".part").replace(out); print(out.read_text())
if __name__ == "__main__":
    mode, parts = sys.argv[1], sys.argv[2:] or ["sim", "real"]; assert mode in ("check", "prepare", "rehearse", "score") and set(parts) <= {"sim", "real"}
    if mode == "check": intact(False); check()
    elif mode == "prepare":
        with pool() as ex: list(ex.map(rl_blue, [(f, s) for f in (0, *F) for s in R.SIZES])); print("READY")
    elif mode == "rehearse": standins(); os.environ["GE_STANDIN"] = "yes"; os.execv(sys.executable, [sys.executable, "-B", __file__, "score", *parts])
    else: intact(FROZEN.exists() if REH else True); score(parts)
