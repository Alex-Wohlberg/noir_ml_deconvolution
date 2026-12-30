"""
final.py check | rehearse | score [sim|real]        the ONE final look at G2, and the development scores (dev.py uses the functions here)
 check     simulates the new fields with Lucy-Richardson (cached), then known answers: truth list ~100, random list ~0. No network is used.
 rehearse  the whole path, both parts, with STAND-INS for every network (a plain inverse filter, 8 channels); no trained network is opened
 score     the result, written to final_sim.txt and final_real.txt; refuses if these exist, if a training is incomplete, or if the rules changed

Rules, unchanged: variable/RULES.md 1-5 with G2 in the place of G, on NEW field seeds (790001-790004), S/N 5 list deciding, S/N 7 second;
P2 of GOALS.md with G2 in the place of G, on the cached frames 0 and 111-114 of realpsf. `blind2` (the same extra step on `blind`) and the old
`G` are reported next to them and decide nothing. All fields, lists, matching, chance and errors come from variable/score.py and realpsf.py themselves.
WORKERS=n: processes (default 2, about 1.5 GB each).
"""
import contextlib, hashlib, importlib.util, multiprocessing, os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
from g2 import *
NIGHT = MY/"overnight/2026-12-29_night"; _s = importlib.util.spec_from_file_location("realpsf", NIGHT/"realpsf/realpsf.py"); R = importlib.util.module_from_spec(_s); sys.modules["realpsf"] = R; _s.loader.exec_module(R); VS = R.VS
torch.set_num_threads(1); V, UNIT = VS.V, VS.UNIT; WORKERS = int(os.environ.get("WORKERS", 2)); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
NEW = ("G2", "blind2"); SEED2 = 2; STEPS2 = int((NETS/"STEPS").read_text()) if (NETS/"STEPS").exists() else None          # length of the chosen training, written by train.sh
SETS = VS.sets; GROUPS = dict(final=700_000, dev_a=100_000, dev_b=200_000)                                               # added to variable/score.py's field seeds
DEV = {f"dev{s}": s for s in (.85, 1., 1.2)}

def use(group):
    """point variable/score.py at another set of field seeds and its own cache; nothing else in it changes"""
    VS.OUT = HERE/"cache"/group; VS.OUT.mkdir(parents=True, exist_ok=True); VS.VarField = lambda patch, pad, seed: VarField(patch=patch, pad=pad, seed=seed+GROUPS[group])
    if group != "final": VS.sets = lambda: {k: nominal(s) for k, s in DEV.items()}
    else: VS.sets = SETS
def standin(a):
    torch.manual_seed(1); n = R.StandIn(a in ("G", "G2"), c=8); nn.init.normal_(n.tail.weight, std=.03)
    if a in NEW: n = Net2(n, c=8); nn.init.normal_(n.d.tail.weight, std=1e-6)
    return n.eval()
def network(a, fake): return standin(a) if fake else load2(a, SEED2, STEPS2) if a in NEW else VS.load(a)
@torch.no_grad()
def run2(a, n, c, T, told=1.):
    """variable/score.py's run() for the two-look networks"""
    q = VS.sets()[c]; N = VS.P+2*VS.MG; true = Batch([q], N); q2 = q if told == 1 else ImageSet(q.truth, [warp(p, told) for p in q.truth], q.noise, q.slope, q.cut); B = told_batch(BASE[a], Batch([q2], N), Batch([nominal()], N))
    return [VS.listed((flux(n(torch.tensor(t["o"])[None], B))[0, V]*B.one[0, V]/true.one[0, V]/UNIT).numpy()) for t in T]
def job(j):
    torch.set_num_threads(1); group, a, c, told, fake = j; use(group); T = VS.truth(c)
    if a in VS.OLD and not fake: return j, VS.run_old(a, T)
    n = network(a, fake); return j, (run2 if a in NEW else VS.run)(a, n, c, T, told)
def measure(j): group, c, m, l = j; use(group); return group, VS.measure((c, m, l))
def fields(j): use(j[0]); VS.field(*j[1:])
pool = lambda: ProcessPool(WORKERS, multiprocessing.get_context("fork"))
from concurrent.futures import ProcessPoolExecutor as ProcessPool
def make_fields(group, conds):
    with pool() as ex: list(ex.map(fields, [(group, c, i) for c in conds for i in range(VS.NF)]))
def results(group, jobs, conds):
    """-> {(condition, list, method): what variable/score.py's measure gives}"""
    with pool() as ex:
        L = {j[1:4]: v for j, v in ex.map(job, jobs)}; todo = [(group, c, m, l) for c in conds for m, l in {"perfect list": None, "LR": None, **{a if t == 1 else f"{a} told x{t}": v for (a, k, t), v in L.items() if k == c}}.items()]
        return {k: v for _, o in ex.map(measure, todo) for k, v in o.items()}
def differ(X, c, s, a, b): d = VS.comps(X[c, s, a]["q"])-np.mean([VS.comps(X[c, s, q]["q"]) for q in (b if isinstance(b, tuple) else (b,))], 0); return d
two = lambda d: (d[0], d[1:].std()); sh = lambda d: f"{d[0]:+.2f} +- {d[1]:.2f}"

def sim(fake):
    """RULES.md rules 1-5 with G2 in the place of G"""
    C = VS.CONDS; make_fields("final", C); J = [("final", a, c, 1., fake) for c in C[:6] for a in ("G2", "blind2", "G", "blind", "P")]+[("final", c, c, 1., fake) for c in ("s075", "s130")]+[("final", "G2", "m32", t, fake) for t in (.97, 1.03)]+[("final", a, c, 1., fake) for a in VS.OLD for c in ("m32", "m32off")]+[("final", "G2", "m32off", 1., fake)]
    X = results("final", J, C); d = lambda c, s, a, b: two(differ(X, c, s, a, b))
    for c in C:
        for s in (7, 5): t = [v for k, v in X.items() if k[:2] == (c, s)]; print("\n"+t[0]["head"]); print("\n".join(v["line"] for v in t))
    for s in (5, 7):
        print(f"\n==== {'RULES 1-5' if s == 5 else 'same comparisons, second list'} (S/N {s} list), points"); ok = {}; Z = ("s075", "s130")
        sp = {c: d(c, s, "G2", c) for c in Z}; bl = {c: d(c, s, "G2", "blind") for c in Z}; old = d("m32", s, "G2", VS.OLD); off = d("m32off", s, "G2", VS.OLD); bias = {c: X[c, s, "G2"]["bias"]-X[c, s, c]["bias"] for c in Z}; wr = {t: d("m32", s, "G2", f"G2 told x{t}") for t in (.97, 1.03)}
        ok[1] = all(v[0] >= -1 for v in sp.values()); ok[2] = all(v[0] >= 3 and v[0] > 2*v[1] for v in bl.values()); ok[3] = old[0] >= -1; ok[4] = all(abs(b) <= .03 for b in bias.values()); ok[5] = all(v[0] < 1.5 for v in wr.values()); al = lambda a, b: {c: sh(d(c, s, a, b)) for c in C[:6]}
        print("1 G2 - specialist   ", {c: sh(v) for c, v in sp.items()}, ok[1]); print("2 G2 - blind        ", {c: sh(v) for c, v in bl.items()}, ok[2]); print("3 G2 - existing nets", sh(old), ok[3], " (with the filter offset those networks know:", sh(off)+")")
        print("4 brightness error, G2 minus specialist, mag", {c: f"{b:+.3f}" for c, b in bias.items()}, ok[4]); print("5 loss when told a wrong PSF", {t: sh(v) for t, v in wr.items()}, ok[5])
        print("  reported: G2 - blind2   ", al("G2", "blind2")); print("            blind2 - blind", al("blind2", "blind")); print("            G2 - G        ", al("G2", "G")); print("            G2 - LR       ", al("G2", "LR")); print("            G2 - blind    ", al("G2", "blind"))
        if s == 5: print("VERDICT rules 1-5"+(" (REHEARSAL, means nothing)" if fake else "")+":", "PASS" if all(ok.values()) else "STOP the idea" if all(v[0] < 1 for v in bl.values()) else "NOT PASSED, failed: "+", ".join(str(k) for k, v in ok.items() if not v))

# ---------------- P2, real light ----------------
@torch.no_grad()
def net_image2(n, a, f, s, batch=4, w=160, c=96):
    """realpsf.net_image for the two-look networks: same windows, same kept part; here the whole window goes through, because the blurring needs it"""
    W = R.W; m = (w-c)//2; k = -(-W//c); x = torch.from_numpy(np.pad(R.degraded(f, s), ((0, 0), (m, m+k*c-W), (m, m+k*c-W)), mode="reflect")); o = np.zeros((k*c, k*c), np.float32); ij = [(i*c, j*c) for i in range(k) for j in range(k)]
    true = Batch([nominal(s)], w+32); told = told_batch(BASE[a], true, Batch([nominal()], w+32))
    for q in (ij[i:i+batch] for i in range(0, len(ij), batch)):
        T = told.pick(torch.zeros(len(q), dtype=torch.long)); z = flux(n(torch.stack([x[:, i:i+w, j:j+w] for i, j in q]), T))[:, V, m:m+c, m:m+c]*T.one[0, V]/true.one[0, V]/UNIT
        for (i, j), t in zip(q, z): o[i:i+c, j:j+c] = t
    return o[:W, :W]
def real_job(j):
    torch.set_num_threads(1); a, f, s, fake = j; assert f in (0, *R.SCORED)
    if a in NEW:
        o = HERE/f"cache/real/{a}_{sha(NETS/f'{a}_{SEED2}.pt')[:10] if not fake else 'x'}_{f}_{s}.npy"
        if fake: im = net_image2(network(a, True), a, f, s)
        else:
            if not o.exists(): o.parent.mkdir(parents=True, exist_ok=True); R.save(o, net_image2(network(a, False), a, f, s))
            im = np.load(o)
    elif fake and a != "LR": im = R.net_image(network(a, True), a, f, s)
    else: im = R.image(a, f, s, False)
    return j[:3], R.listed(im)
def real(fake):
    M = ("LR", "G2", "blind2", "G", "blind")+(() if fake else ("P", "small2")); F_ = R.SCORED; J = [(a, f, s, fake) for a in M for s in R.SIZES for f in (0, *F_)]; D = {}
    with pool() as ex: C = dict(ex.map(real_job, J))
    for s in R.SIZES:
        T = [R.planted(f, s) for f in F_]; f = np.concatenate([t["f"] for t in T]); g = (f >= 4) & (f < 16); cells = R.cell_of(T); z = {m: VS.zero([C[m, k, s] for k in F_], T) for m in M}; print(f"\n######## PSF {s} times as wide. {len(f)} planted stars, {g.sum()} of true S/N 4-16")
        for n5 in R.LISTS:
            N = int((C["LR", 0, s]["f"]/z["LR"] >= n5).sum()); print(f"\nlist of {N} sources on the clean frame (LR above S/N {n5}){'' if n5 == 5 else ', secondary'}")
            for m in M:
                o = R.evaluate(C[m, 0, s], [C[m, k, s] for k in F_], T, R.threshold(C[m, 0, s], N), z[m]); D[s, n5, m] = r = VS.comps(VS.sums(o, g, cells)); b = np.isfinite(o[2]) & (f >= 20) & (f < 100); bins = [VS.comp(o, ((f >= a) & (f < e))*1.) for a, e in ((4, 6), (6, 9), (9, 16))]
                print(f"  {m:7s} complete {r[0]:5.1f} +- {r[1:].std():.1f}  chance {100*o[1][g].mean():4.1f} | S/N 4-6 {bins[0]:.1f}, 6-9 {bins[1]:.1f}, 9-16 {bins[2]:.1f} | listed clean {o[3]}, planted frames {np.mean([a-o[3] for a in o[4]]):+.0f} each, planted found {o[0].sum()/len(F_):.0f} of {len(f)/len(F_):.0f} | light scale {z[m]:.3f}, brightness error S/N 20-100 {np.median(o[2][b]) if b.any() else np.nan:+.3f} mag")
            print("  differences: "+"   ".join(f"{a} - {b} {sh(two(D[s, n5, a]-D[s, n5, b]))}" for a, b in (("G2", "LR"), ("G2", "blind"), ("G2", "blind2"), ("G2", "G"), ("blind2", "blind"))))
    ok = lambda d: d[0] >= 2 and d[0] > 2*d[1]; Q = [(f"G2 - LR at {s}", two(D[s, 5, "G2"]-D[s, 5, "LR"])) for s in R.SIZES]+[("G2 - blind at 1.3", two(D[1.3, 5, "G2"]-D[1.3, 5, "blind"]))]
    print("\nP2 rules (S/N 5 list; each at least +2.0 points and above 2 sigma)"); [print(f"  {'yes' if ok(d) else 'NO '}  {n} {sh(d)}") for n, d in Q]; print("VERDICT P2"+(" (REHEARSAL, means nothing)" if fake else "")+":", "PASS" if all(ok(d) for _, d in Q) else "FAIL")

def intact():
    """rules and scorers are the frozen ones"""
    for d, f in ((HERE.parent, "RULES.sha256"), (NIGHT, "GOALS.sha256"), (NIGHT, "realpsf/FROZEN.sha256")):
        for l in (d/f).read_text().splitlines():
            h, p = l.split(maxsplit=1); p = p.strip().lstrip("*"); q = next((x for x in (d/p, MY/p, d/Path(p).name) if x.exists()), None); print(f"{'unchanged' if q and sha(q) == h else 'CHANGED  '} {p}"); assert q and sha(q) == h, p
def check():
    use("final"); make_fields("final", VS.CONDS); bad = 0
    for f in (VS.check, R.check):
        try: f()
        except SystemExit as e: bad += bool(e.code)
    print("ALL PASS" if not bad else "SOMETHING FAILED"); sys.exit(bad)
if __name__ == "__main__":
    mode, part = sys.argv[1], sys.argv[2:] or ["sim", "real"]; assert mode in ("check", "rehearse", "score") and set(part) <= {"sim", "real"}; intact()
    if mode == "check": check()
    for p in part:
        if mode == "rehearse": print("\nSTAND-INS FOR EVERY NETWORK: the numbers mean nothing"); dict(sim=sim, real=real)[p](True); continue
        out = HERE/f"final_{p}.txt"; assert not out.exists(), f"{out} exists: the look has been taken"; assert STEPS2, "no trained pair"; [network(a, False) for a in (*NEW, *VS.STEPS)]
        with open(str(out)+".part", "w") as h, contextlib.redirect_stdout(h): print("checkpoints", {a: sha(NETS/f"{a}_{SEED2}.pt") for a in NEW}, "final.py", sha(__file__)); dict(sim=sim, real=real)[p](False)
        Path(str(out)+".part").replace(out); print(out.read_text())
