"""
psf_check.py fields | score - RULES.md, validity 3: a 3% PSF error must move the gain by < 1.5 points.
The TRUE blur of a new simulated field is 3% wider or narrower than the PSF every method assumes; same stars, places and noise draw as
the `test` field. Settings are the ones chosen on `tune` with the right PSF. Both the network and the rival see the wrong PSF.
"""
import sys, itertools, numpy as np, torch
from scipy.ndimage import affine_transform
import score_sim as Q
M, L, S, O, N = Q.M, Q.L, Q.S, Q.O, Q.N; W = {"wide": 1.03, "narrow": .97}
def field(k):
    f = O/f"sim_{k}.npz"
    if k not in W: return Q.field(k)
    if not f.exists():
        sf = S.StarField(patch=128, seed=1)
        class Big(S.StarField):
            def scenes(self, n, **a): return super().scenes(1, **a)          # one field, not 64: see score_sim.field
        g = Big(patch=N, seed=72); g.ped = sf.ped; K = []
        for n in S.PSFS:
            p = np.nan_to_num(S.fits.getdata(M.H/n).astype(float)).squeeze(); c = (np.array(p.shape)//2).astype(float); q = affine_transform(p, [1/W[k]]*2, c-c/W[k], order=3); q /= q.sum(); z = np.zeros((g.N, g.N)); h, w = q.shape; z[:h, :w] = q; K.append(np.fft.rfft2(np.roll(z, (-(h//2), -(w//2)), (0, 1))))
        g.otf = torch.tensor(np.stack(K), dtype=torch.complex64); o, _, (s, st, _) = g.scenes(1, plain=True); q = (st[1][2]-g.pad).numpy(); i = ((q >= 0) & (q < N)).all(1); np.savez(f, o=o[0].numpy(), p=q[i]-.5, f=np.stack([(st[b][1]/S.SIGMA_DET[b]).numpy()[i] for b in (0, 1)], 1))
    return dict(np.load(f))
if __name__ == "__main__":
    from rl_rival import rl, recipe_psf, FILES
    from benchmark_eval import sky_stats
    torch.set_num_threads(2)
    if sys.argv[1] == "fields":
        a, b = field("test"), field("wide"); assert np.allclose(a["p"], b["p"]) and np.allclose(a["f"], b["f"])
        for k in W: t = field(k); x = np.pad(t["o"][1].astype(float)/S.SCALE[1], 32, mode="reflect"); _, r = next(rl(x, recipe_psf("f555w"), [FILES["f555w"][4]])); np.save(O/f"sim_rl_f555w_{k}.npy", r[32:-32, 32:-32].astype(np.float32)); print(k, "done", flush=True)
        sys.exit()
    R = {}; n = M.Net("cat"); c0 = torch.load(O/"ck_cat_1.pt", weights_only=False); n.load_state_dict(c0["e"])
    for k in ("tune", "test", "wide", "narrow"):
        t = field(k); im = np.load(O/f"sim_rl_f555w_{k}.npy").astype(float)*S.SCALE[1]/S.SIGMA_DET[1]
        for i, j in itertools.product(range(0, N, 128), repeat=2): im[i:i+128, j:j+128] -= sky_stats(im[i:i+128, j:j+128])[0]
        g = O/f"cache/cat_{k}_{c0['k']}.npy"
        if not g.exists():
            (O/"cache").mkdir(exist_ok=True)
            with torch.no_grad(): np.save(g, n(M.filters(torch.tensor(t["o"])[None]))[0].numpy())
        c, _ = L.dedupe(L.claims(np.load(g).astype(float))); q = {("rival", sm): (lambda p: dict(p, r=p["f"]))(L.peaks(im, sm)) for sm in (0, .5, .7)}
        for cut in (2.5, 4., 5.5, 7.): q["cat", cut] = dict(p=c["p"], f=np.sinh(c["av"]), r=L.score_of(c, cut))
        for sm, e in itertools.product((0, .5, .7), (.25, .5, 1)): q["rival+rank", (sm, e)] = dict(q["rival", sm], r=q["rival", sm]["f"]*L.nearby(c["mass"], q["rival", sm]["p"])**e)
        R[k] = t, q
    def ev(k, key, base):
        t, q = R[k][0], R[k][1][key]; i = np.argsort(-q["r"])[:base]; e = dict(p=q["p"][i], f=q["f"][i]); T = Q.cKDTree(e["p"]); b = t["f"][:, 1] > 25; _, j = T.query(t["p"][b]); e["f"] = e["f"]/np.median(e["f"][j]/t["f"][b, 1]); return Q.match(e, t)*1.-Q.chance(e, t)
    for sig in (7, 5):
        base = {k: int((R[k][1]["rival", 0]["f"] >= sig*.93).sum()) for k in R}; lab = {k: (lambda m: (m >= 22.5) & (m < 24))(Q.mag(R[k][0]["f"][:, 1])) for k in R}
        best = {a: max((x for x in R["tune"][1] if x[0] == a), key=lambda x: ev("tune", x, base["tune"])[lab["tune"]].mean()) for a in ("cat", "rival", "rival+rank")}; print(f"rival at about {sig} sigma, settings {best}"); G = {}
        for k in ("test", "wide", "narrow"):
            h = {a: ev(k, best[a], base[k])[lab[k]] for a in best}; G[k] = {a: h[a]-h["rival"] for a in ("cat", "rival+rank")}
            print(f"   {k:6s} list {base[k]}: "+"  ".join(f"{a} - rival {100*d.mean():+.1f}+-{100*d.std()/len(d)**.5:.1f}" for a, d in G[k].items())+("" if k == "test" else "   change "+"  ".join(f"{a} {100*(G[k][a]-G['test'][a]).mean():+.1f}+-{100*(G[k][a]-G['test'][a]).std()/len(G[k][a])**.5:.1f}" for a in G[k])))
