"""
score.py fields | check | rehearse | score        the one look at the variable-PSF test. Rules: RULES.md (fixed before any training).
 fields    simulate the test fields and run Lucy-Richardson on them (cached, no network involved)
 check     known answers: the truth list must score about 100%, a random list about 0 (no network involved)
 rehearse  the whole scoring path with UNTRAINED stand-ins, so that `score` cannot fail on its one run
 score     the result; refuses to run unless every training is complete

Choices the rules left open, fixed here before the look:
 - fields are 576 px (periodic), cut to 544, and scored in the inner 512, so no method is judged at its edges
 - every method: own sky removed per 128 px block, sources = local maxima after 0.7 px smoothing, light = 3x3 sum (as on the real frame)
 - each list is put on the true scale with ONE factor, from stars above S/N 25, before the 1 mag cut; rule 4 uses the raw scale
 - S/N is on the project's scale, where S/N 4-16 is F555W 22.5-24 in M32, as RULES.md says: varfield's bare noise unit times UNIT = 2.57.
   (The first version of this file used the bare unit, so its "S/N 4-16" was F555W 23.5-25. Found by comparing list lengths with
   the real frame, corrected 29 December before any network was scored.)
 - Lucy-Richardson: 640 iterations as the rival, with the PSF that blurred the field
"""
import sys; from net import *
sys.path.insert(0, str(MY/"overnight/sim")); from concurrent.futures import ProcessPoolExecutor
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter, maximum_filter, uniform_filter
from benchmark_eval import sky_stats
P, MG, NF, V = 544, 16, 4, 1; OUT = H/"cache"; RL = 640
psf_file = lambda f: (lambda p: np.pad(p/p.sum(), (SIZE-31)//2))(np.nan_to_num(S.fits.getdata(MY/f).astype(float)).squeeze())
def sets():
    return dict(s075=nominal(.75), s130=nominal(1.3), m32=nominal(), moffat=ImageSet([analytic(f, "moffat") for f in (3.24, 3.7)]),
                other=ImageSet([psf_file("psf_50_true.fits")]*2), noise3=ImageSet(noise=(3., 3.)), m32off=nominal())
UNIT = S.SIGMA_DET[V]/float(Batch([nominal()], 64).one[0, V])
CONDS = tuple(sets())                                     # m32off: M32 with the 0.13 px filter offset the EXISTING networks were trained with; fairness check of rule 3
def field(c, i):
    f = OUT/f"{c}_{i}.npz"
    if not f.exists():
        OUT.mkdir(exist_ok=True); torch.set_num_threads(1); keep = S.OFFSET; S.OFFSET = (-.046, .122) if c == "m32off" else keep
        B = Batch([sets()[c]], P+2*MG); sim = VarField(patch=P, pad=MG, seed=90_001+i); o, _, st = sim.fields(B, plain=True); S.OFFSET = keep
        from simlib import rl
        s, p, fl = st[V]; p, fl = p.double().numpy(), fl.double().numpy(); g = ((p >= MG-.5) & (p < P-MG-.5)).all(1)
        r = rl(np.pad(o[0, V].numpy().astype(float)/S.SCALE[V], 32, mode="reflect"), sets()[c].truth[V], RL)[32:-32, 32:-32]*S.SCALE[V]
        t = f.with_suffix(".tmp.npz"); np.savez(t, o=o[0].numpy(), p=p[g]-MG, f=fl[g]/float(B.one[0, V]), rl=r/float(B.one[0, V])); t.replace(f)
    q = dict(np.load(f)); q["f"], q["rl"] = q["f"]/UNIT, q["rl"]/UNIT; return q
def listed(im):
    """image in S/N = 1 units -> sources of the inner 512 px"""
    z = np.array(im, float)
    for a in range(0, P, 136):
        for b in range(0, P, 136): z[a:a+136, b:b+136] -= sky_stats(z[a:a+136, b:b+136])[0]
    k = gaussian_filter(z, .7); y, x = np.nonzero((k == maximum_filter(k, 3)) & (k > 0)); q = np.clip(np.pad(z, 1), 0, None); W = [(i, j, q[y+1+i, x+1+j]) for i in (-1, 0, 1) for j in (-1, 0, 1)]; T = sum(w for *_, w in W)+1e-9
    p = np.c_[x+sum(j*w for _, j, w in W)/T, y+sum(i*w for i, _, w in W)/T]-MG; f = (9*uniform_filter(z, 3))[y, x]; g = ((p >= -.5) & (p < 511.5)).all(1) & (f > 0); return dict(p=p[g], f=f[g])
def match(c, p, f, rad=1.5, dm=1.):
    """index of the listed source that belongs to each true star (-1: none); each source used once, nearest pairs first (arch_v2/score_sim.py)"""
    d, j = cKDTree(c["p"]).query(p, k=6, distance_upper_bound=rad); i = np.repeat(np.arange(len(p))[:, None], 6, 1); ok = np.isfinite(d); d, i, j = d[ok], i[ok], j[ok]
    k = abs(2.5*np.log10(np.clip(c["f"][j], 1e-3, None)/f[i])) < dm; hit, used = np.full(len(p), -1), np.zeros(len(c["p"]), bool)
    for q in np.flatnonzero(k)[np.argsort(d[k], kind="stable")]:
        if hit[i[q]] < 0 and not used[j[q]]: hit[i[q]] = j[q]; used[j[q]] = True
    return hit
def zero(lists, T):
    r = []
    for c, t in zip(lists, T): g = t["f"] > 25; d, j = cKDTree(c["p"]).query(t["p"][g]); k = d < 1; r.append(c["f"][j[k]]/t["f"][g][k])
    return float(np.median(np.concatenate(r)))
def evaluate(lists, T, n, z):
    """one method, one condition, list of the n brightest over all fields -> hit, chance (per true star), brightness error in mag on the raw scale"""
    cut = np.sort(np.concatenate([c["f"] for c in lists]))[-min(n, sum(len(c["f"]) for c in lists))]; h, ch, e = [], [], []
    for c, t in zip(lists, T):
        k = c["f"] >= cut; q = dict(p=c["p"][k], f=c["f"][k]/z); m = match(q, t["p"], t["f"]); h.append(m >= 0); ch.append(match(q, (t["p"]+.5+[7, 5]) % 512-.5, t["f"]) >= 0)
        e.append(np.where(m >= 0, -2.5*np.log10(np.clip(q["f"][m]*z, 1e-9, None)/t["f"]), np.nan))
    return np.concatenate(h), np.concatenate(ch), np.concatenate(e)
DRAW = np.vstack([np.ones(64), np.stack([np.bincount(q, minlength=64) for q in np.random.default_rng(0).integers(0, 64, (2000, 64))])])      # row 0 = the sample itself
def sums(o, g, cells): return np.stack([np.bincount(cells, w, 64) for w in (g*o[0], g*o[1], g*1.)])                                        # hits, chance hits, stars per cell
def comps(q): h, c, n = DRAW@q[0], DRAW@q[1], DRAW@q[2]; return 100*(h-c)/(n-c)                                                             # completeness of the sample and of every resampling
def comp(o, w): h, c = (w*o[0]).sum()/w.sum(), (w*o[1]).sum()/w.sum(); return 100*(h-c)/(1-c)
def measure(j):
    """one method on one condition: everything the tables need"""
    c, m, l = j; T = truth(c); l = [dict(p=t["p"], f=t["f"]) for t in T] if m == "perfect list" else listed_rl(c, T) if m == "LR" else l; N = lengths(c, T)[2]; f = np.concatenate([t["f"] for t in T]); g = (f >= 4) & (f < 16); z = zero(l, T); out = {}
    cells = np.concatenate([16*i+(np.clip(t["p"][:, 1]+.5, 0, 511)//128).astype(int)*4+(np.clip(t["p"][:, 0]+.5, 0, 511)//128).astype(int) for i, t in enumerate(T)]); fa = sum(len(q["f"]) for q in l)
    for s in (7, 5):
        o = evaluate(l, T, N[s], z); b = np.isfinite(o[2]) & (f >= 20) & (f < 100); k = (f >= 8) & (f < 16) & np.isfinite(o[2]); k7 = min(N[s], fa); q = sums(o, g, cells); bias = float(np.median(o[2][b])) if b.any() else np.nan; v = comps(q)
        out[c, s, m] = dict(q=q, bias=bias, head=f"{c}: list of {N[s]} (LR above S/N {s}); {g.sum()} stars of S/N 4-16", line=f"  {m:14s} {v[0]:5.1f} +- {v[1:].std():.1f}   chance {100*o[1][g].mean():.1f}   listed {k7}, real {int(o[0].sum())}, false {k7-int(o[0].sum())}   scale {z:.3f}   brightness error S/N 20-100 {bias:+.3f} mag   scatter S/N 8-16 {1.4826*np.median(abs(o[2][k]-np.median(o[2][k]))) if k.any() else np.nan:.3f}")
    return out
def truth(c): return [field(c, i) for i in range(NF)]
def lengths(c, T): l = [listed(t["rl"]) for t in T]; z = zero(l, T); f = np.concatenate([q["f"] for q in l])/z; return l, z, {s: int((f >= s).sum()) for s in (7, 5)}
# ---- networks ----
STEPS = dict(G=12000, P=12000, blind=12000, s075=6000, s130=6000); OLD = ("ab_new_1", "base_2")
def load(a, fake=False):
    n = Net(a == "G"); f = H/f"nets/{a}_1.pt"
    if fake: return n
    c = torch.load(f, weights_only=False); assert c["k"] == STEPS[a], f"{a} is at step {c['k']} of {STEPS[a]}"; n.load_state_dict(c["e"]); return n.eval()
@torch.no_grad()
def run(a, n, c, T, told=1.):
    """network a on condition c, told a PSF `told` times as wide as the true one; F555W in true S/N = 1 units"""
    q = sets()[c]; N = P+2*MG; true = Batch([q], N); q2 = q if told == 1 else ImageSet(q.truth, [warp(p, told) for p in q.truth], q.noise, q.slope, q.cut); B = told_batch(a, Batch([q2], N), Batch([nominal()], N))
    return [listed((flux(n(*inputs(torch.tensor(t["o"])[None], B)))[0, V]*B.one[0, V]/true.one[0, V]/UNIT).numpy()) for t in T]
@torch.no_grad()
def run_old(name, T):
    import ab_net as M; f = MY/("overnight/sim/cache/ab_new_1.pt" if name == "ab_new_1" else "overnight/2026-12-28_night/nets/base_2.pt"); n = M.Net(); n.load_state_dict(torch.load(f, weights_only=False)["e"]); n.eval()
    return [listed(M.flux(n(M.filters(torch.tensor(t["o"])[None])))[0, V].numpy()) for t in T]
def job(j):
    torch.set_num_threads(1); a, c, told, fake = j; T = truth(c)
    if a == "RL": return j, listed_rl(c, T)
    if a in OLD: return j, run_old(a, T)
    torch.manual_seed(1); n = load(a, fake)
    if fake: nn.init.normal_(n.tail.weight, std=.03)
    return j, run(a, n, c, T, told)
def listed_rl(c, T): return [listed(t["rl"]) for t in T]
def main(fake):
    if not fake: [load(a) for a in STEPS]                 # stops here if a training is not complete
    J = [(a, c, 1., fake) for c in CONDS[:6] for a in STEPS if not (a[0] == "s" and c != a)]+[("G", "m32", t, fake) for t in (.97, 1.03)]+[(a, c, 1., fake) for a in OLD for c in ("m32", "m32off")]+[("G", "m32off", 1., fake)]
    with ProcessPoolExecutor(3) as ex:
        L = {j[:3]: v for j, v in ex.map(job, J)}; todo = [(c, m, l) for c in CONDS for m, l in {"perfect list": None, "LR": None, **{a if t == 1 else f"{a} told x{t}": v for (a, k, t), v in L.items() if k == c}}.items()]
        R = {k: v for o in ex.map(measure, todo) for k, v in o.items()}
    print("UNTRAINED STAND-INS: the numbers mean nothing" if fake else f"networks complete: {STEPS}")
    for c in CONDS:
        for s in (7, 5): t = [v for k, v in R.items() if k[:2] == (c, s)]; print("\n"+t[0]["head"]); print("\n".join(v["line"] for v in t))
    def diff(c, s, a, b): d = comps(R[c, s, a]["q"])-np.mean([comps(R[c, s, q]["q"]) for q in (b if isinstance(b, tuple) else (b,))], 0); return d[0], d[1:].std()
    for s in (5, 7):
        print(f"\n==== {'RULES' if s == 5 else 'same comparisons, second list'} (S/N {s} list), points"); ok = {}; sh = lambda d: f"{d[0]:+.2f} +- {d[1]:.2f}"
        sp = {c: diff(c, s, "G", c) for c in ("s075", "s130")}; bl = {c: diff(c, s, "G", "blind") for c in sp}; old = diff("m32", s, "G", OLD); off = diff("m32off", s, "G", OLD); bias = {c: R[c, s, "G"]["bias"]-R[c, s, c]["bias"] for c in sp}; wr = {t: diff("m32", s, "G", f"G told x{t}") for t in (.97, 1.03)}
        ok[1] = all(d[0] >= -1 for d in sp.values()); ok[2] = all(d[0] >= 3 and d[0] > 2*d[1] for d in bl.values()); ok[3] = old[0] >= -1; ok[4] = all(abs(b) <= .03 for b in bias.values()); ok[5] = all(d[0] < 1.5 for d in wr.values())
        print("1 G - specialist   ", {c: sh(d) for c, d in sp.items()}, ok[1]); print("2 G - blind        ", {c: sh(d) for c, d in bl.items()}, ok[2]); print("3 G - existing nets", sh(old), ok[3], " (with the filter offset those networks know:", sh(off)+")")
        print("4 brightness error, G minus specialist, mag", {c: f"{b:+.3f}" for c, b in bias.items()}, ok[4]); print("5 loss when told a wrong PSF", {t: sh(d) for t, d in wr.items()}, ok[5]); print("  reported: G - P", {c: sh(diff(c, s, "G", "P")) for c in CONDS[:6]}); print("            G - LR", {c: sh(diff(c, s, "G", "LR")) for c in CONDS[:6]}); print("            G - blind", {c: sh(diff(c, s, "G", "blind")) for c in ("m32", "moffat", "other", "noise3")})
        if s == 5: print("VERDICT:", "PASS" if all(ok.values()) else "STOP the idea" if all(d[0] < 1 for d in bl.values()) else "UNDECIDED, failed: "+", ".join(str(k) for k, v in ok.items() if not v))
def check():
    bad = 0
    for c in CONDS:
        T = truth(c); base, zb, N = lengths(c, T); f = np.concatenate([t["f"] for t in T]); g = (f >= 4) & (f < 16); r = np.random.default_rng(0); w = g*1.
        full = [dict(p=t["p"], f=t["f"]) for t in T]; tr = comp(evaluate(full, T, 10**9, 1.), w); rnd = [dict(p=r.uniform(-.5, 511.5, (len(q["p"]), 2)), f=r.permutation(q["f"])) for q in base]; ra = comp(evaluate(rnd, T, N[7], zb), w); lr = comp(evaluate(base, T, N[7], zb), w); top = comp(evaluate(full, T, N[7], 1.), w)
        ok = tr > 98 and abs(ra) < 1.5; bad += not ok; print(f"{'PASS' if ok else 'FAIL'} {c:7s} truth list {tr:.1f}  random list {ra:+.2f}  |  stars {len(f)}, of S/N 4-16 {g.sum()}, list lengths {N}, LR {lr:.1f}, perfect list of that length {top:.1f}, LR light scale {zb:.3f}")
    sys.exit(bool(bad))
if __name__ == "__main__":
    a = sys.argv[1]
    if a == "fields":
        with ProcessPoolExecutor(2) as ex: list(ex.map(field, *zip(*[(c, i) for c in CONDS for i in range(NF)]))); print("fields ready")
    elif a == "check": check()
    else: main(a == "rehearse")
