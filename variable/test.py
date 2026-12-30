"""Checks before any training: the M32 setting equals the old simulator; the units do what they should; descriptors of M32 are zero."""
from net import *
torch.set_num_threads(2); ok = lambda n, c, x="": print(("PASS " if c else "FAIL ")+n, x)
v = VarField(patch=96, seed=5); L = S.HERE/"m32_starlist_v2.npy"; w = S.StarField(stars=L, patch=96, seed=5); w.ped = v.ped; B = Batch([nominal()]*3, 128); N = 128
for pl in (True, False):
    v.gen.manual_seed(11); w.gen.manual_seed(11); a, ta, _ = v.fields(B, plain=pl); b, tb, _ = w.scenes(3, plain=pl); ok(f"M32 setting = old simulator (plain={pl})", bool(torch.equal(ta, tb)) and float((a-b).abs().max()/b.std()) < 1e-4, f"largest difference {float((a-b).abs().max()):.2e} counts, image spread {float(b.std()):.0f}")
x, d = inputs(b, B); ok("descriptor length", d.shape[1] == NUM, d.shape); ok("M32's PSF and noise numbers are 0", bool(d[:, :18].abs().max() < 1e-5), f"{float(d[:, :18].abs().max()):.1e}"); print("     crowding numbers", d[0, 18:].numpy().round(2), "input spread per map", x.std((0, 2, 3)).numpy().round(2))
R = [random_set(np.random.default_rng(i)) for i in range(6)]; Q = Batch(R, 128); v.gen.manual_seed(3); o, t, st = v.fields(Q)
ok("light kept by every PSF", bool(((Q.truth[:, :, 0, 0].real-1).abs() < 1e-5).all())); k = 7.3; Q2 = Batch(R, 128); Q2.noise = Q.noise*k*k; Q2.slope = Q.slope*k; a, da = inputs(o, Q); c, dc = inputs(o*k+500, Q2)
ok("inputs do not change when an image is rescaled and offset", bool((a-c).abs().max() < 2e-3) and bool((da-dc).abs().max() < 2e-3), f"{float((a-c).abs().max()):.1e} {float((da-dc).abs().max()):.1e}")
s, p, f = st[1]; i = int(((p > 20) & (p < 76)).all(1).float().mul(f).argmax()); px = (p[i]+.5).floor().long(); ok("star list and truth image agree", float(t[s[i], 1, px[1], px[0]]) >= float(f[i])*.999, f"{float(f[i]):.0f} {float(t[s[i], 1, px[1], px[0]]):.0f}")
im = torch.zeros(1, 2, 96, 96); E = Batch([nominal(1.3)], 128); pp = torch.tensor(np.stack(E.sets[0].truth), dtype=torch.float32); im[0, :, 48-22:48+23, 48-22:48+23] = pp*E.one[0][:, None, None]*50; m, _ = inputs(im+300, E); ok("a star of S/N 50 has matched-filter value 50", bool(((torch.sinh(m[0, [1, 4], 48, 48]*3)-50).abs() < 1.5).all()), torch.sinh(m[0, [1, 4], 48, 48]*3).numpy().round(2))
for a in ("G", "blind"): n = Net(a == "G"); z = n(*inputs(o, told_batch(a, Q, Batch([nominal()], 128)))); l = loss(z, t, o, Q, Q.one); l.backward(); ok(f"{a} trains", bool(torch.isfinite(l)), f"loss {l.item():.3f}, {sum(q.numel() for q in n.parameters())} weights")
print("sizes seen in 400 random sets: concentration number spread", np.std([random_set(np.random.default_rng(i)).psf_numbers[1, 0] for i in range(60)]).round(2))
