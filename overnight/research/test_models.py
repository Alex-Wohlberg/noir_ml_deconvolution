"""Shape, gradient and sanity tests plus the size table. No training. OMP_NUM_THREADS=1 python test_models.py"""
import time, torch, torch.nn.functional as F
import models as M, starfield as S
torch.set_num_threads(1); torch.manual_seed(0); ok = lambda n, c: (print(("PASS " if c else "FAIL ")+n, flush=True), bad.append(n) if not c else None); bad = []
NETS = dict(Baseline=M.Baseline, CatalogueNet=M.CatalogueNet, MeanFluxNet=M.MeanFluxNet, RenderRefine=M.RenderRefine, LocalCrossAttention=M.LocalCrossAttention)
sf = S.StarField(patch=64, seed=3); x, c, idl, band = sf.batch(4, 0.); t = torch.tensor([0, 4, 50, 188]); ab = M.cosine_alpha_bar(1000); a = ab[t][:, None, None, None]; eps = torch.randn_like(x); xt = a.sqrt()*x+(1-a).sqrt()*eps
for w in (32, 48, 192):
    tgt = M.count(M.Baseline(w), 64, 64)[0]; print(f"\n matched to the present design at {w} channels\n {'net':20s} width  parameters  ratio   G multiply-adds per 128 px tile")
    for n, f in NETS.items():
        st = 4 if n == "LocalCrossAttention" else 1; cw = w if n == "Baseline" else M.match(f, tgt, 8, 400, st); p, m = M.count(f(cw)); print(f" {n:20s} {cw:4d}  {p:10d}  {p/tgt:.3f}   {m/1e9:.2f}")
print()
for n, f in NETS.items():
    net = f(24); o = net(xt, c, t); ch = {"CatalogueNet": 9, "MeanFluxNet": 2}.get(n, 1); ok(f"{n}: output {tuple(o.shape)}", o.shape == (4, ch, 64, 64))
    if n == "MeanFluxNet": l = M.mean_flux_loss(o, c, idl)
    elif n == "CatalogueNet":
        fl = torch.stack([idl[:2, 0], idl[2:, 0]], 1); v = (fl[:, 1] > 3*S.SIGMA_DET[1]).nonzero(); s, y, xx = v.T; xy = torch.stack([xx, y], 1)+.5; fx = fl[s, :, y, xx]      # rows 0,1 = F435W of scenes 0,1
        l = M.catalogue_loss(o, c, torch.cat([s, s+2]), torch.cat([xy, xy]).float(), torch.cat([fx, fx]))
    else: l = F.mse_loss(o, eps)
    l.backward(); g = [q.grad for q in net.parameters() if q.grad is not None]; ok(f"{n}: loss {l.item():.3f} and gradients finite", bool(torch.isfinite(l)) and all(torch.isfinite(q).all() for q in g) and sum(q.abs().sum() for q in g) > 0)
    # same answer in the middle of a large frame as on a cut-out, i.e. usable on any tile size
    if n in ("Baseline", "LocalCrossAttention"):
        net = f(24); torch.nn.init.normal_(net.tail.weight, std=.02); big = torch.rand(1, 4, 160, 160)*.3; big[:, 3] = 1; tt = torch.tensor([10])
        with torch.no_grad(): d = net(big[:, :1], big[:, 1:], tt)[..., 72:88, 72:88]-net(big[:, :1, 16:144, 16:144], big[:, 1:, 16:144, 16:144], tt)[..., 56:72, 56:72]
        ok(f"{n}: independent of tile size (max difference {d.abs().max():.1e})", d.abs().max() < 1e-4)
# physics: with the true ideal image the leftover must be pure noise, without a star it must point at that star
sf = S.StarField(patch=128, seed=4); r = M.Render(); o, tr, _ = sf.scenes(3, plain=True); z = torch.cat([S.encode(o[:, b:b+1], S.NORM[b]["observed"]) for b in (0, 1)]); fl = torch.cat([torch.full((3, 1, 128, 128), float(b)) for b in (0, 1)]); cond = torch.cat([z, z*0, fl], 1)
zi = M.S.encode(torch.cat([tr[:, 0:1], tr[:, 1:2]]), M.IDEAL); q = torch.sinh(r(zi, cond)[..., 20:-20, 20:-20]); q0 = torch.sinh(r(zi*0, cond)[..., 20:-20, 20:-20])
for b in (0, 1): print(f" leftover in noise units, {S.BANDS[b]}: with the true stars {q[3*b:3*b+3, 0].std():.2f}, with an empty guess {q0[3*b:3*b+3, 0].std():.2f}")
# exact check of the blur against the simulator's own Fourier blur, away from the edge
for b in (0, 1):
    big = torch.zeros(1, 1, sf.N, sf.N); big[..., sf.pad:-sf.pad, sf.pad:-sf.pad] = tr[:1, b:b+1]; w = torch.fft.irfft2(torch.fft.rfft2(big)*sf.otf[b], s=(sf.N, sf.N))[..., 36:-36, 36:-36]; d = (r.blur(big, torch.tensor([b]))[..., 36:-36, 36:-36]-w).abs().max()/w.max()
    ok(f"Render: blur equals the simulator's, {S.BANDS[b]} (largest difference {d:.1e} of the peak)", d < 1e-4)
# NOTE: a first version of this test demanded that the true stars explain the tile to the noise. That FAILED (1.23 and 1.50 noise units):
# the simulator rounds each star to a whole pixel in `ideal` but not in the observed tile, and adds unresolved starlight. See diag_render.py.
ok("Render: true stars explain most of the observed tile", all(q[3*b:3*b+3, 0].std() < .6*q0[3*b:3*b+3, 0].std() for b in (0, 1)))
flux = tr[2, 1, 40:88, 40:88]; i = flux.argmax(); y0, x0 = 40+int(i)//48, 40+int(i) % 48; z1 = zi[5:6].clone(); z1[0, 0, y0, x0] = 0; m = r(z1, cond[5:6])[0, 1]; j = int(m[24:104, 24:104].argmax()); ok(f"Render: a removed star is found at its place ({x0},{y0}) -> ({24+j % 80},{24+j//80})", abs(24+j % 80-x0) <= 1 and abs(24+j//80-y0) <= 1)
n = M.log_sigma_time(M.Baseline(24)); e = n.t_embed[0](torch.tensor([1, 2, 50, 60])); ok("log-sigma embedding runs, same parameter count", n(xt, c, t).shape == x.shape and M.count(n)[0] == M.count(M.Baseline(24))[0])
# the weighted flux loss is minimised by the mean flux: two equally likely truths for one observed tile
c1 = c[2:3]; tru = torch.zeros(2, 1, 64, 64); tru[0, 0, 30, 30] = 4000.; mean = 2000.; val = lambda f: (((f-tru[:, 0, 30, 30])/(4*M.noise_sigma(c1)[0, 0, 30, 30]))**2).mean(); ok("flux loss prefers the mean flux", val(mean) < min(val(1500.), val(2500.)))
for w in (32,):
    net = M.Baseline(w); op = torch.optim.AdamW(net.parameters()); X, C, _, _ = S.StarField(patch=64, seed=9).batch(16, .15); tt = torch.randint(0, 250, (16,)); t0 = time.time()
    for _ in range(3): F.mse_loss(net(X, C, tt), X).backward(); op.zero_grad()
    print(f"timing, not training: one forward+backward at {w} channels, 16 tiles of 64 px, 1 thread on a busy machine: {(time.time()-t0)/3:.2f} s")
print("\nALL PASS" if not bad else f"\nFAILED: {bad}")
