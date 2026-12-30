"""Known answers for g2.py, before any training. Prints PASS/FAIL."""
from g2 import *
torch.set_num_threads(1); ok = lambda n, c, x="": print(("PASS " if c else "FAIL ")+n, x, flush=True)
class Exact(VarField):
    """stars at pixel centres (snap), noise and unresolved light switched off or on"""
    snap, noisy = True, True
    def rand(s, *a): r = super().rand(*a); return ((r*s.N).floor()+.5)/s.N if s.snap and len(a) == 2 and a[1] == 2 else r
    def randn(s, *a): r = super().randn(*a); return r if s.noisy else 0*r
v = Exact(patch=128, pad=0, seed=5); FAINT = S.FAINT; sets = {f"size {z}": nominal(z) for z in (.7, .85, 1., 1.2, 1.4)}
sets |= {"noise x0.25": ImageSet(noise=(.25, .25)), "noise x4": ImageSet(noise=(4., 4.)), "slope x2": ImageSet(slope=(2., 2.)), "no cut-off": ImageSet(cut=(9., 9.)), "sharp, cut 0.22": ImageSet(nominal(.7).truth, cut=(.22, .22)), "two Gaussians": ImageSet([analytic(f, "gauss", halo=.3) for f in (3.24, 3.7)])}
S.FAINT = (0., 0.)
def draw(q, snap, noisy, seed=1, n=6, pad=0):
    v.snap, v.noisy = snap, noisy; v.gen.manual_seed(seed); B = Batch([q]*n, 128); o, t, _ = v.fields(B, plain=True); return o, t, B
print("true ideal image, no noise, stars at pixel centres: residual e in sigma, and residual in counts over the brightest pixel")
for k, q in sets.items(): o, t, B = draw(q, True, False); e, r, *_ = explain(t, o, B, 0, 2); ok(k, bool(e.abs().max() < .05), f"largest |e| {float(e.abs().max()):.4f}, brightest star {float((t/B.one[:, :, None, None]).max()):.0f} sigma")
print("same, noisy: e must have variance 1. Columns: F435W, F555W; all pixels | pixels within 2 px of stars above 30 sigma")
for k, q in sets.items():
    o, t, B = draw(q, True, True, n=16); e, r, *_ = explain(t, o, B, 0, 0); near = F.max_pool2d((t/B.one[:, :, None, None] > 30).float(), 5, 1, 2) > 0; V = e.var((0, 2, 3)).numpy(); W = np.array([float(e[:, b][near[:, b]].var()) for b in (0, 1)]); mu = e.mean((0, 2, 3)).numpy(); ok(k, bool((abs(V-1) < .08).all() and (abs(W-1) < .15).all() and (abs(mu) < .15).all()), f"variance {V.round(3)} | {W.round(3)}   mean {mu.round(3)}")
print("stars anywhere in their pixel, no noise and noisy: rms of e near stars above 30 sigma without (sub=0) and with (1, 2, 3) the sub-pixel fit")
for k in ("size 0.7", "size 1.0", "size 1.4", "sharp, cut 0.22"):
    for noisy in (False, True):
        o, t, B = draw(sets[k], False, noisy, n=16); near = F.max_pool2d((t/B.one[:, :, None, None] > 30).float(), 5, 1, 2) > 0; R = [[float((explain(t, o, B, 0, s)[0][:, b][near[:, b]]**2).mean()**.5) for b in (0, 1)] for s in (0, 1, 2, 3)]; print("     ", k, "noisy   " if noisy else "no noise", np.array(R).round(2).tolist())
S.FAINT = FAINT; o, t, B = draw(sets["size 1.0"], False, True, n=16); print("      with the simulator's unresolved starlight, which nobody can explain star by star: variance of e", explain(t, o, B, 0, 2)[0].var((0, 2, 3)).numpy().round(2))
src = Source("G", 77, 78, 20); o, t, B, T = src(); e = explain(t, o, T, 16, 2)[0]; print("      training scene, told PSF up to 4% wrong, untold noise factor: variance of e", e.var((0, 2, 3)).numpy().round(2))
# networks
for arm in ("G2", "blind2"):
    s = Source(BASE[arm], 77, 78, 20); o, t, B, T = s(); g = base_net(BASE[arm]).eval(); n = Net2(base_net(BASE[arm]), passes=2); ok(arm+" equals its first network at step 0", bool(torch.equal(n(o, T), g(*[a.contiguous(memory_format=torch.channels_last) if a.dim() == 4 else a for a in inputs(o, T)]))))
    nn.init.normal_(n.d.tail.weight, std=.03); l = loss(n(o, T), t, o, B, T.one); l.backward(); G = [p.grad for p in n.d.parameters()]; ok(arm+" gradients finite, first network untouched", all(q is not None and bool(q.isfinite().all()) for q in G) and all(p.grad is None for p in n.base.parameters()), f"loss {l.item():.3f}")
n = Net2(base_net("G"), passes=1); nn.init.normal_(n.d.tail.weight, std=.03); w = VarField(patch=320, pad=16, seed=3); B = Batch([nominal()], 352); o, _, _ = w.fields(B, plain=True)
with torch.no_grad():
    full = n(o, B)[..., 112:208, 112:208]; print("window size: same 96 px of a 320 px field cut out with margins; G2 with random D, and G alone; median and 99.9% difference of z (stars: z ~ 0.5-2)")
    for m in (16, 32, 48, 64): q = Batch([nominal()], 96+2*m+32); oo = o[..., 112-m:208+m, 112-m:208+m]; z = n(oo, q)[..., m:m+96, m:m+96]; g0 = n.base(*inputs(o, B))[..., 112:208, 112:208]; g1 = n.base(*inputs(oo, q))[..., m:m+96, m:m+96]; f_ = lambda a: f"{float(a.abs().median()):.4f} {float(a.abs().flatten().quantile(.999)):.4f}"; print(f"      margin {m}: G2 {f_(z-full)}   G {f_(g1-g0)}")
    t = w.fields(B, plain=True)[1]*0; e0 = explain(t, o, B)[0][..., 112:208, 112:208]; print("window size, residual e of an empty model, sigma: constant shift from the sky median of the window, and what else changes (std inside the 96 px)")
    for m in (16, 32, 48, 64): D = explain(t[..., :96+2*m, :96+2*m], o[..., 112-m:208+m, 112-m:208+m], Batch([nominal()], 96+2*m+32))[0][..., m:m+96, m:m+96]-e0; print(f"      margin {m}: shift {D.mean((0, 2, 3)).numpy().round(3)}, rest {D.std((0, 2, 3)).numpy().round(3)}")
k = 7.3; Q = B; Q2 = Batch([nominal()], 352); Q2.noise = Q.noise*k*k; Q2.slope = Q.slope*k
with torch.no_grad(): d = (n(o, Q)-n(o*k+500, Q2)).abs().max(); ok("rescaling and offsetting the image changes nothing", float(d) < 5e-3, f"{float(d):.1e}")
if (NETS/"G2_2.pt").exists():
    for a in ("G2", "blind2"):
        n = load2(a); g = base_net(BASE[a]); ok(a+": first network inside the trained file is still the original", all(torch.equal(p, q) for p, q in zip(n.base.parameters(), g.parameters())))
        with torch.no_grad():
            T = lambda N: told_batch(BASE[a], Batch([nominal()], N), Batch([nominal()], N)); c = np.s_[..., 112:208, 112:208]; full = n(o, T(352))[c]; print("     ", a, "TRAINED: largest-window result against a 96 px core cut out with margin m; median and 99.9% difference of z")
            for m in (16, 32, 48, 64): z = n(o[..., 112-m:208+m, 112-m:208+m], T(96+2*m+32))[..., m:m+96, m:m+96]; print(f"      margin {m}: {f_(z-full)}")
