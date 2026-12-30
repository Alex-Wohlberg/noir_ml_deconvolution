"""
realpsf.py MODE [FRAMES...]     goal P2 of ../GOALS.md: real M32 light with a wider PSF, and the scorer for it.

 make [FRAMES]   degraded frames f{frame}_{size}.npy, (2, 2048, 2048) float32, network units. Default frames 0 111 112 113 114 (0 = clean)
 verify          is the degraded frame right? filter, noise power on real sky, shape and light of planted stars (frames 0, 111-114)
 rl [FRAMES]     Lucy-Richardson on them, F555W, cached; one process, one thread
 small [FRAMES]  images of the existing small networks (cached; `rehearse` and `score` make them if missing)
 check           known answers for the scorer: truth list 100, random list 0, 60% of the planted stars 60 (needs LR of frame 0 only)
 rehearse        whole scoring path with stand-ins for G, P, blind (class StandIn), plus LR and the existing small networks, which are real
 score           THE ONE LOOK. Refuses unless G, P and blind are complete (12000 steps)

HOW A FRAME IS MADE. k = M32's PSF, k_s = the same PSF s times as wide. Filter g = k_s/k in Fourier space, |g| <= 1, so k*g = k_s.
Smoothing leaves a fraction |g|^2 of the noise at each frequency; noise with the missing fraction 1-|g|^2 is added, with the variance
the pixel should have (NOISE + NSLOPE x light above sky), so the total is again M32's noise. F555W noise stops at VCUT as in the real frame.
Every frame has its own noise seed. 

SCORING is variable/score.py's (same functions: match, zero, resampling), on 2048 px and real planted stars:
 - S/N unit of a degraded frame: one_s x UNIT, the light of an isolated S/N = 1 star under k_s
 - sources: own sky removed per 128 px block, maxima after 0.7 px smoothing, 3x3 light, 8 px frame edge left out
 - list length N = LR sources above S/N 5 (second list: 7) on the clean degraded frame; each method's brightness cut comes from its OWN clean list
 - chance = the same test on the method's clean-frame list
 - errors: 2000 paired resamplings of the 64 sky cells of 256 px, all frames pooled in a cell (they hold the same real stars)
WORKERS=n in the environment runs n processes (default 1); allow about 1.5 GB each.
Frames 115-118 are for the second agent (P3): they can be made and LR-run here, `score` and `rehearse` never open them.
"""
import hashlib, importlib.util, os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parent; MY = R.parents[2]; sys.dont_write_bytecode = True
sys.path[:0] = [str(MY/"variable"), str(MY/"overnight/sim"), str(MY)]
import torch, scipy.fft as sf
import simlib as L
from net import *                                                             # variable/: S, Batch, inputs, nominal, told_batch, flux, warp, m32_psf
_s = importlib.util.spec_from_file_location("var_score", MY/"variable/score.py"); VS = importlib.util.module_from_spec(_s); _s.loader.exec_module(VS)
torch.set_num_threads(1)
SIZES, SCORED, HELD = (1.15, 1.3), (111, 112, 113, 114), (115, 116, 117, 118); W, V, EPS, PAD = 2048, 1, 1e-6, 64
BANDS = L.BANDS; PF = MY/"overnight/2026-12-28_night/frames"; OUT = R/"frames"; ARMS = ("G", "P", "blind"); LISTS = (5, 7); EDGE = 8
name = lambda f, s: f"f{f}_{s}"
OFFSET = L.TGT[BANDS[V]]-L.A[BANDS[V]]*L.MED[BANDS[V]]                       # network units = A x raw counts + OFFSET: the rival works on raw counts, as its own recipe does
ONE = {s: float(Batch([nominal(s)], 64).one[0, V]) for s in (1., *SIZES)}; UNIT = VS.UNIT      # network units per bare S/N, and the project's scale

# ---------------- frames ----------------
def network_units(f, b):
    im = L.rd(PF/f"ast{f}_{b}.fits" if f else L.FILES[b][0]); return L.A[b]*(im-L.MED[b])+L.TGT[b]
def grid(N): return np.hypot(np.fft.fftfreq(N)[:, None], np.fft.rfftfreq(N)[None])
def transfer(p, N):
    q = np.zeros((N, N)); q[:SIZE, :SIZE] = p; return sf.rfft2(np.roll(q, (-(SIZE//2),)*2, (0, 1)))
def filt(b, s, N):
    """transfer of the degrading filter"""
    k = m32_psf(b); K, Q = transfer(k, N), transfer(warp(k, s), N); G = Q*K.conj()/(abs(K)**2+EPS)*(1+EPS); return G/np.maximum(abs(G), 1)
def smooth(im, b, s):
    x = np.pad(im, PAD, mode="reflect"); G = filt(b, s, len(x)); return sf.irfft2(sf.rfft2(x)*G, x.shape), G
def degrade(im, b, s, seed):
    x, G = smooth(im, b, s); var = np.maximum(S.NOISE[b]+S.NSLOPE[b]*(x-S.SKY[b]), .4*S.NOISE[b]); H = np.sqrt(np.maximum(1-abs(G)**2, 0))
    if b == V: H = H*(grid(len(x)) < S.VCUT)
    z = np.random.default_rng(seed).standard_normal(x.shape)*np.sqrt(var); return (x+sf.irfft2(sf.rfft2(z)*H, x.shape))[PAD:-PAD, PAD:-PAD]
def save(f, a): t = f.with_name(f.stem+".tmp.npy"); np.save(t, a); t.replace(f)
def make(frames):
    OUT.mkdir(exist_ok=True)
    for f in frames:
        for s in SIZES:
            o = OUT/(name(f, s)+".npy")
            if o.exists(): print(o.name, "exists"); continue
            t = time.time(); save(o, np.stack([degrade(network_units(f, B), b, s, [20261229, f, round(100*s), b]) for b, B in enumerate(BANDS)]).astype(np.float32)); print(f"{o.name} {time.time()-t:.0f} s", flush=True)
def degraded(f, s): return np.load(OUT/(name(f, s)+".npy"))
def planted(f, s):
    t = np.load(PF/f"ast{f}_stars.npz"); return dict(p=np.c_[t["x"], t["y"]], f=t["fv"]*L.A[BANDS[V]]/(ONE[s]*UNIT), v=t["v"])

def ring_power(im, rings, n=64):
    """median over n px tiles of the power in each frequency ring, white noise of variance v -> v"""
    w = np.outer(np.hanning(n), np.hanning(n)); w /= np.sqrt((w**2).mean()); a, e = (q//n for q in im.shape); t = im[:a*n, :e*n].reshape(a, n, e, n).swapaxes(1, 2).reshape(-1, n, n); t = t-np.median(t, (1, 2), keepdims=True)
    P = abs(np.fft.fft2(t*w))**2/n**2; k = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.fftfreq(n)[None]); return np.array([np.median(P[:, (k >= a) & (k < e)].mean(1)) for a, e in rings])
def simulated(s, n=4, P=512):
    """the simulator's M32 with this PSF: what the networks were trained to expect"""
    B = Batch([nominal(s)]*n, P+2*PAD); o, _, _ = VarField(patch=P, pad=PAD, seed=77).fields(B, plain=True); return o.numpy().astype(float)
def stack(d, st, G=None):
    """mean image of planted stars per unit of light, each moved to the pixel centre; d = planted - clean"""
    g = (st["f"] > 25) & ((st["p"] > 40) & (st["p"] < W-40)).all(1); r = 22; u, v = np.fft.fftfreq(45)[:, None], np.fft.fftfreq(45)[None]; o = []
    for (x, y), f in zip(st["p"][g], st["f"][g]):
        i, j = int(round(y)), int(round(x)); c = d[i-r:i+r+1, j-r:j+r+1]; o.append(np.fft.ifft2(np.fft.fft2(c)*np.exp(2j*np.pi*(u*(y-i)+v*(x-j)))).real/f)
    return np.mean(o, 0), len(o)
def verify():
    N = W+2*PAD; k = grid(N); print("power per frequency ring, degraded real frame against the simulator with the same PSF (size 1 = the real frame itself): real/simulated = ratio")
    for s in (1., *SIZES):
        sim, d = simulated(s), degraded(0, s) if s > 1 else np.stack([network_units(0, B) for B in BANDS])
        for b, B in enumerate(BANDS):
            g = [(a/100, a/100+.04) for a in range(2, 26 if b else 50, 4)]; x, y = ring_power(d[b], g), ring_power(np.concatenate(list(sim[:, b])), g); print(f"  {B} size {s}: "+"  ".join(f"{a:.2f}-{e:.2f}: {p:.0f}/{q:.0f} = {p/q:.2f}" for (a, e), p, q in zip(g, x, y)))
    for b, B in enumerate(BANDS):
        clean = network_units(0, B); rings = ((.35, .4), (.4, .45), (.45, .5)) if b == 0 else ((.20, .22), (.22, .235), (.235, .25)); p0 = ring_power(clean, rings)
        for s in SIZES:
            K, G, Q = transfer(m32_psf(b), N), filt(b, s, N), transfer(warp(m32_psf(b), s), N); pk = sf.irfft2(Q, (N, N)).max(); err = lambda m: 100*abs(sf.irfft2((K*G-Q)*m, (N, N))).max()/pk
            print(f"\n{B} size {s}: |k*g - k_s| / max k_s = {err(1):.3f}%"+(f" (below the F555W cut-off, where the frame has signal: {err(k < S.VCUT):.4f}%)" if b else "")+f"; light kept: g(0) = {G[0, 0].real:.6f}, largest |g| {abs(G).max():.4f}")
            d0 = degraded(0, s)[b]; p1 = ring_power(d0, rings); ps = ring_power(smooth(clean, b, s)[0][PAD:-PAD, PAD:-PAD], rings)
            print("  real sky, clean frame, power per ring "+"  ".join(f"{a}-{e}: original {x:.0f}, smoothed only {z:.0f}, degraded {y:.0f}, ratio {y/x:.3f}" for (a, e), x, y, z in zip(rings, p0, p1, ps)))
            tot, sh = [], []
            for f in SCORED:
                raw = network_units(f, B)-clean; st = planted(f, s); t = np.load(PF/f"ast{f}_stars.npz"); st["f"] = np.where(st["f"] > 25, t["fv" if b else "fb"]*L.A[B], 0.); q = dict(p=st["p"], f=st["f"])
                for i, im in enumerate((raw, smooth(raw, b, s)[0][PAD:-PAD, PAD:-PAD])):
                    m, n = stack(im, q); (tot if i else sh).append((m, n))
            for lab, l, w in (("before", sh, m32_psf(b)), ("after ", tot, warp(m32_psf(b), s))):
                n = sum(x[1] for x in l); m = sum(x[0]*x[1] for x in l)/n; y, x = np.indices(m.shape)-22; r = np.hypot(x, y); a = (m*w).sum()/(w*w).sum()
                print(f"  planted stars {lab} ({n} stacked): light / known light: PSF fit {a:.4f}, within 12 px {m[r <= 12].sum()/w[r <= 12].sum():.4f}; peak {m[22, 22]/w[22, 22]:.4f}; largest difference from the PSF {100*abs(m-w).max()/w.max():.2f}% of its peak")

# ---------------- methods ----------------
def rl_image(f, s):
    """Lucy-Richardson, 640 iterations, told k_s, F555W; light per pixel in network units"""
    o = OUT/f"rlraw_{name(f, s)}.npy"                                          # rl_*.npy (first version) had the sky OFFSET too bright; kept, unused
    if not o.exists():
        t = time.time(); x = (degraded(f, s)[V].astype(np.float64)-OFFSET)/S.SCALE[V]; r = L.rl(np.pad(x, 32, mode="reflect"), warp(m32_psf(V), s), VS.RL)[32:-32, 32:-32]*S.SCALE[V]
        save(o, r.astype(np.float32)); print(f"{o.name} {(time.time()-t)/60:.1f} min", flush=True)
    return np.load(o)
@torch.no_grad()
def net_image(n, arm, f, s, batch=4, w=160, c=96, reach=17):
    """network n of arm `arm` on frame f, in windows of w px whose inner c px are kept. F555W, S/N = 1 units of the degraded frame.
    Input maps, sky median and crowding come from the whole window; the convolutions then run only on the c px plus their reach (17 px), which changes nothing in the kept part."""
    m = (w-c)//2; k = -(-W//c); x = torch.from_numpy(np.pad(degraded(f, s), ((0, 0), (m, m+k*c-W), (m, m+k*c-W)), mode="reflect")); o = np.zeros((k*c, k*c), np.float32); ij = [(i*c, j*c) for i in range(k) for j in range(k)]
    true = Batch([nominal(s)], w+32); told = told_batch(arm, true, Batch([nominal()], w+32))
    for a in range(0, len(ij), batch):
        q = ij[a:a+batch]; T = told.pick(torch.zeros(len(q), dtype=torch.long)); a_, d = inputs(torch.stack([x[:, i:i+w, j:j+w] for i, j in q]), T); e = np.s_[:, :, m-reach:m+c+reach, m-reach:m+c+reach]; z = flux(n(a_[e].contiguous(memory_format=torch.channels_last), d))[:, V, reach:reach+c, reach:reach+c]*T.one[0, V]/true.one[0, V]/UNIT
        for (i, j), t in zip(q, z): o[i:i+c, j:j+c] = t
    return o[:W, :W]
OLD_FILES = (MY/"overnight/sim/cache/ab_new_1.pt", MY/"overnight/2026-12-28_night/nets/base_2.pt")
@torch.no_grad()
def old_image(f, s):
    """existing small networks (know only M32's PSF), mean image, in strips as overnight/sim/ab_score.py"""
    import ab_net as M; x = M.filters(torch.from_numpy(degraded(f, s))[None]); o = 0
    for p in OLD_FILES:
        n = M.Net(); n.load_state_dict(torch.load(p, weights_only=False)["e"]); n.eval(); g = []
        for i in range(0, W, 256): a, e = max(0, i-24), min(W, i+280); g.append(M.flux(n(x[:, :, a:e]))[0, V, i-a:i-a+256])
        o = o+torch.cat(g).numpy()/len(OLD_FILES)
    return o*float(M.S0.SIGMA_DET[V])/(ONE[s]*UNIT)
class StandIn(Net):
    """UNTRAINED network at 1e-6 strength on top of its own input map 3, a plain inverse filter with the PSF the arm is told. Purely untrained
    weights gave dips at the stars and so found nothing, which tested nothing; this must find stars, at the right place and with the right light."""
    def forward(s, x, d): return torch.asinh(torch.sinh(3*x[:, [2, 5]])/3)/3+1e-6*super().forward(x, d)
def network(arm, fake):
    """trained weights (stops if the training is not complete), or an untrained stand-in (8 channels instead of 24, to save an hour; same code path)"""
    if not fake: return VS.load(arm)
    torch.manual_seed(1); n = StandIn(arm == "G", c=8); nn.init.normal_(n.tail.weight, std=.03); return n.eval()
def image(m, f, s, fake):
    if m == "LR": return rl_image(f, s)/(ONE[s]*UNIT)
    if m == "small2": o = OUT/f"small2_{name(f, s)}.npy"
    elif fake: return net_image(network(m, True), m, f, s)
    else: o = OUT/f"net_{m}_{hashlib.sha256((VS.H/f'nets/{m}_1.pt').read_bytes()).hexdigest()[:10]}_{name(f, s)}.npy"
    if not o.exists(): save(o, (old_image(f, s) if m == "small2" else net_image(network(m, False), m, f, s)).astype(np.float32))
    return np.load(o)

# ---------------- scoring ----------------
def listed(im):
    """variable/score.py's `listed` for a whole frame"""
    z = np.array(im, float)
    for a in range(0, W, 128):
        for b in range(0, W, 128): z[a:a+128, b:b+128] -= VS.sky_stats(z[a:a+128, b:b+128])[0]
    k = VS.gaussian_filter(z, .7); y, x = np.nonzero((k == VS.maximum_filter(k, 3)) & (k > 0)); q = np.clip(np.pad(z, 1), 0, None); w = [(i, j, q[y+1+i, x+1+j]) for i in (-1, 0, 1) for j in (-1, 0, 1)]; T = sum(v for *_, v in w)+1e-9
    p = np.c_[x+sum(j*v for _, j, v in w)/T, y+sum(i*v for i, _, v in w)/T]; f = (9*VS.uniform_filter(z, 3))[y, x]; g = ((p >= EDGE) & (p < W-EDGE)).all(1) & (f > 0); return dict(p=p[g], f=f[g])
def threshold(c, n): return np.sort(c["f"])[-min(n, len(c["f"]))]
def evaluate(c0, lists, T, cut, z):
    """hit, chance hit, brightness error (raw scale) of every planted star of all frames; list lengths"""
    keep = lambda c: (lambda k: dict(p=c["p"][k], f=c["f"][k]/z))(c["f"] >= cut); base = keep(c0); h, ch, e, n = [], [], [], []
    for c, t in zip(lists, T):
        q = keep(c); m = VS.match(q, t["p"], t["f"]); h.append(m >= 0); ch.append(VS.match(base, t["p"], t["f"]) >= 0); n.append(len(q["f"]))
        e.append(np.where(m >= 0, -2.5*np.log10(np.clip(q["f"][m]*z, 1e-9, None)/t["f"]), np.nan))
    return np.concatenate(h), np.concatenate(ch), np.concatenate(e), len(base["f"]), n
cell_of = lambda T: np.concatenate([(np.clip(t["p"][:, 1], 0, W-1)//256).astype(int)*8+(np.clip(t["p"][:, 0], 0, W-1)//256).astype(int) for t in T])
def cat_job(j): return j, listed(image(*j))
def main(fake, workers=int(os.environ.get("WORKERS", 1))):
    if not fake: [network(a, False) for a in ARMS]                                # stops here if a training is not complete
    from concurrent.futures import ProcessPoolExecutor
    methods = ("LR", "small2", *ARMS); miss = [name(f, s) for s in SIZES for f in (0, *SCORED) if not (OUT/f"rlraw_{name(f, s)}.npy").exists()]; assert not miss, f"run `rl` first, missing {miss}"
    J = [(m, f, s, fake) for m in methods for s in SIZES for f in (0, *SCORED)]
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex: C = {j[:3]: c for j, c in ex.map(cat_job, J)}
    else: C = {j[:3]: cat_job(j)[1] for j in J}
    print("REHEARSAL: G, P and blind are STAND-INS (a plain inverse filter, told the PSF of its arm), no trained network was used. LR and small2 are real." if fake else f"networks complete: {ARMS}"); D = {}
    for s in SIZES:
        T = [planted(f, s) for f in SCORED]; f = np.concatenate([t["f"] for t in T]); v = np.concatenate([t["v"] for t in T]); g = (f >= 4) & (f < 16); cells = cell_of(T); z = {m: VS.zero([C[m, k, s] for k in SCORED], T) for m in methods}
        print(f"\n######## PSF {s} times as wide. {len(f)} planted stars, {g.sum()} of true S/N 4-16 (F555W {v[g].min():.2f}-{v[g].max():.2f}), {(f > 25).sum()} above S/N 25 set the light scale")
        for n5 in LISTS:
            N = int((C["LR", 0, s]["f"]/z["LR"] >= n5).sum()); print(f"\nlist of {N} sources on the clean frame (LR above S/N {n5}){'' if n5 == 5 else ', secondary'}")
            for m in methods:
                o = evaluate(C[m, 0, s], [C[m, k, s] for k in SCORED], T, threshold(C[m, 0, s], N), z[m]); q = VS.sums(o, g, cells); D[s, n5, m] = r = VS.comps(q); b = np.isfinite(o[2]) & (f >= 20) & (f < 100); one = [VS.comp(o, (g & (fr == k))*1.) for fr in [np.repeat(SCORED, [len(t["f"]) for t in T])] for k in SCORED]
                bins = [VS.comp(o, ((f >= a) & (f < e))*1.) for a, e in ((4, 6), (6, 9), (9, 16))]; extra = np.mean([a-o[3] for a in o[4]])
                print(f"  {m:7s} complete {r[0]:5.1f} +- {r[1:].std():.1f}  chance {100*o[1][g].mean():4.1f} | S/N 4-6 {bins[0]:.1f}, 6-9 {bins[1]:.1f}, 9-16 {bins[2]:.1f} | by frame "+" ".join(f"{x:.1f}" for x in one)+f" | listed clean {o[3]}, planted frames {extra:+.0f} each, planted found {o[0].sum()/len(SCORED):.0f} of {len(f)/len(SCORED):.0f} | light scale {z[m]:.3f}, brightness error S/N 20-100 {np.median(o[2][b]) if b.any() else np.nan:+.3f} mag")
            dif = lambda a, b: (lambda d: (d[0], d[1:].std()))(D[s, n5, a]-D[s, n5, b])
            print("  differences: "+"   ".join(f"{a} - {b} {x[0]:+.2f} +- {x[1]:.2f}" for a, b in (("G", "LR"), ("G", "blind"), ("G", "P"), ("G", "small2"), ("small2", "LR")) for x in [dif(a, b)]))
    dif = lambda s, a, b: (lambda d: (d[0], d[1:].std()))(D[s, 5, a]-D[s, 5, b]); ok = lambda d: d[0] >= 2 and d[0] > 2*d[1]; R_ = [(f"G - LR at {s}", dif(s, "G", "LR")) for s in SIZES]+[("G - blind at 1.3", dif(1.3, "G", "blind"))]
    print("\nP2 rules (S/N 5 list; each at least +2.0 points and above 2 sigma)"); [print(f"  {'yes' if ok(d) else 'NO '}  {n} {d[0]:+.2f} +- {d[1]:.2f}") for n, d in R_]; print("VERDICT P2"+(" (REHEARSAL, means nothing)" if fake else "")+":", "PASS" if all(ok(d) for _, d in R_) else "FAIL")
def check():
    bad = 0; r = np.random.default_rng(0)
    for s in SIZES:
        c = listed(rl_image(0, s)/(ONE[s]*UNIT)); T = [planted(f, s) for f in SCORED]; f = np.concatenate([t["f"] for t in T]); g = ((f >= 4) & (f < 16))*1.; none = dict(p=np.zeros((1, 2))-99, f=np.ones(1)); one = dict(p=c["p"], f=c["f"])
        put = lambda c, t, k: dict(p=np.vstack([c["p"], t["p"][k]]), f=np.r_[c["f"], t["f"][k]]); rnd = lambda: dict(p=r.uniform(EDGE, W-EDGE, c["p"].shape), f=r.permutation(c["f"])); N = int((c["f"] >= 5).sum()); cut = threshold(c, N); sub = [r.random(len(t["f"])) < .6 for t in T]; true = 100*np.average(np.concatenate(sub), weights=g)
        rows = [("planted truth list alone", evaluate(none, [dict(p=t["p"], f=t["f"]) for t in T], T, 0, 1.), 100, .01), ("truth list added to the real field", evaluate(one, [put(c, t, slice(None)) for t in T], T, 0, 1.), 100, 1.),
                ("random list", evaluate(rnd(), [rnd() for _ in T], T, cut, 1.), 0, 1.5), ("random 60% of the planted, alone", evaluate(none, [dict(p=t["p"][k], f=t["f"][k]) for t, k in zip(T, sub)], T, 0, 1.), true, .01),
                ("random 60% added to the real field", evaluate(one, [put(c, t, k) for t, k in zip(T, sub)], T, 0, 1.), true, 1.5), ("nothing added: clean list twice", evaluate(one, [one]*len(T), T, cut, 1.), 0, .01)]
        print(f"size {s}: {len(f)} planted, {int(g.sum())} of S/N 4-16, clean LR list {len(c['f'])}, above S/N 5 (LR's raw scale) {N}")
        for n, o, want, tol in rows: x = VS.comp(o, g); k = abs(x-want) <= tol; bad += not k; print(f"  {'PASS' if k else 'FAIL'} {n:36s} {x:6.2f}  expected {want:.2f}  chance {100*(o[1]*g).sum()/g.sum():.1f}")
    sys.exit(bool(bad))
if __name__ == "__main__":
    mode, fr = sys.argv[1], [int(a) for a in sys.argv[2:]] or [0, *SCORED]; assert set(fr) <= {0, *SCORED, *HELD}
    if mode == "make": make(fr)
    elif mode == "verify": verify()
    elif mode == "rl": [rl_image(f, s) for f in fr for s in SIZES[::-1]]
    elif mode == "small": [(image("small2", f, s, True), print(f"small2 {name(f, s)} ready", flush=True)) for f in fr for s in SIZES]
    elif mode == "check": check()
    elif mode in ("rehearse", "score"): main(mode == "rehearse")
    else: raise SystemExit(__doc__)
