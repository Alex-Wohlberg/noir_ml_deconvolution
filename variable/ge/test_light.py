"""test_light.py: is the unresolved starlight measured right on CROWDED fields? Simulated fields (own seed), start list = the true stars above a limit, so the truth is known: the simulator's smooth light plus the summed light^2 of
all stars below the limit, per pixel. Second line of each set: started from G's own peaks, as in use; there the stars G misses count as unresolved too, so it must lie above."""
from dev import *; ONLY = sys.argv[1:]; use("ge_tune"); print("V F435W, F555W and correlation: measured | truth | ratio", flush=True)
for name, q in {"size 0.85": nominal(.85), "size 1.0": nominal(), "size 1.2": nominal(1.2), "noise x0.25": ImageSet(noise=(.25, .25)), "noise x4": ImageSet(noise=(4., 4.))}.items():
    if ONLY and name not in ONLY: continue
    P = VS.P+32; B = Batch([q], P); sm = VarField(patch=VS.P, pad=16, seed=555_001); I, J = [], []; tr = []; n = network("G"); m = model(q)
    for _ in range(3):
        o, _, st = sm.fields(B, plain=True); o = o[0].numpy(); x = st[1][1].double().numpy()-0.; f = np.stack([st[b][2].double().numpy() for b in (0, 1)], 1); ins = ((x > -6) & (x < VS.P+6)).all(1); k = f[:, 1] > 2*m.SD[1]; I.append((o, x[ins & k], f[ins & k])); w = ~k & ins; tr.append(np.r_[(f[w]**2).sum(0), np.prod(f[w], 1).sum()]/(VS.P+12)**2); J.append((o, *peaks(netimage(n, o, q, "G"), 136)))
    t = np.mean(tr, 0); F0 = np.array(S.FAINT); T = F0+t[:2]; cr = (.95*np.sqrt(F0.prod())+t[2])/np.sqrt(T.prod()); a = evi.estimate(I, m, start=0.); b = evi.estimate(J, m)
    print(f"{name:12s} true list above S/N 2: {a.V.round(0)} {a.rho:.3f} | {T.round(0)} {cr:.3f} | {np.round(a.V/T, 2)}\n             G's peaks above S/N 1: {b.V.round(0)} {b.rho:.3f}", flush=True)
