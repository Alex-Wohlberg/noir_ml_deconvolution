"""
score_sim.py rival|score STEP... - the networks and the rival's method on NEW simulated sky with known stars.
 rival   make the fields (two of 1024 px: `tune` and `test`) and run the rival's method on them (once)
 score   choose every free setting on `tune`, print the result on `test`: completeness at equal list size, 1.5 px, 1 mag
"""
import sys, itertools, numpy as np, torch
from scipy.spatial import cKDTree
import net as M, lists as L
S = M.S; O = M.H/"overnight/arch_v2"; N = 1024
def field(k):
    f = O/f"sim_{k}.npz"
    if not f.exists():
        sf = S.StarField(patch=128, seed=1)
        class Big(S.StarField):                                              # the constructor draws 64 fields to measure the sky: 10 GB at this size. One is enough, and its result is replaced
            def scenes(self, n, **k): return super().scenes(1, **k)
        g = Big(patch=N, seed={"tune": 71, "test": 72}[k]); g.ped = sf.ped; o, _, (s, st, _) = g.scenes(1, plain=True); q = (st[1][2]-g.pad).numpy(); i = ((q >= 0) & (q < N)).all(1); np.savez(f, o=o[0].numpy(), p=q[i]-.5, f=np.stack([(st[b][1]/S.SIGMA_DET[b]).numpy()[i] for b in (0, 1)], 1))
    return dict(np.load(f))
def match(c, t, rad=1.5, dm=1.):
    """which true stars are found: a listed source within rad and dm, each source used ONCE, nearest pairs first (corrected 2026-12-27: it could count for several true stars)."""
    d, j = cKDTree(c["p"]).query(t["p"], k=6, distance_upper_bound=rad); i = np.repeat(np.arange(len(j))[:, None], 6, 1); ok = np.isfinite(d); d, i, j = d[ok], i[ok], j[ok]
    k = abs(2.5*np.log10(np.clip(c["f"][j], 1e-3, None)/t["f"][i, 1])) < dm; hit, used = np.zeros(len(t["p"]), bool), np.zeros(len(c["p"]), bool)
    for q in np.flatnonzero(k)[np.argsort(d[k], kind="stable")]:
        if not hit[i[q]] and not used[j[q]]: hit[i[q]] = used[j[q]] = True
    return hit
def chance(c, t):  # same list, true stars moved by 7 px
    q = dict(t, p=(t["p"]+[7, 5]) % N); return match(c, q)
mag = lambda s: 23.49-2.5*np.log10(s/6.46)                                     # S/N units -> catalogue F555W
if __name__ == "__main__":
    if sys.argv[1] == "rival":
        from rl_rival import rl, recipe_psf, FILES
        b, k = sys.argv[2], sys.argv[3]; t = field(k); x = np.pad(t["o"][{"f435w": 0, "f555w": 1}[b]].astype(float)/S.SCALE[b == "f555w"], 32, mode="reflect"); _, r = next(rl(x, recipe_psf(b), [FILES[b][4]])); np.save(O/f"sim_rl_{b}_{k}.npy", r[32:-32, 32:-32].astype(np.float32)); sys.exit()
    torch.set_num_threads(2); R = {}
    for k in ("tune", "test"):
        t = field(k); im = np.load(O/f"sim_rl_f555w_{k}.npy").astype(float)*S.SCALE[1]/S.SIGMA_DET[1]
        from benchmark_eval import sky_stats
        for i, j in itertools.product(range(0, N, 128), repeat=2): im[i:i+128, j:j+128] -= sky_stats(im[i:i+128, j:j+128])[0]
        z = {}
        with torch.no_grad():
            x = M.filters(torch.tensor(t["o"])[None])
            for kind in ("cat", "mean"):
                c = torch.load(O/f"ck_{kind}_1.pt", weights_only=False); R["steps", kind] = c["k"]; g = O/f"cache/{kind}_{k}_{c['k']}.npy"
                if not g.exists(): (O/"cache").mkdir(exist_ok=True); n = M.Net(kind); n.load_state_dict(c["e"]); np.save(g, n(x)[0].numpy())
                z[kind] = torch.tensor(np.load(g))
        R[k] = t, im, z["cat"].double().numpy(), M.flux(z["mean"])[1].double().numpy()
    print("steps", R["steps", "cat"], R["steps", "mean"])
    def lists(k):
        t, im, zc, zm = R[k]; c, dup = L.dedupe(L.claims(zc)); out = {}
        for sm in (0, .5, .7):
            for nm, I in (("rival", im), ("mean", zm)): q = L.peaks(I, sm); out[nm, sm] = dict(q, r=q["f"])
        for cut in (2.5, 4., 5.5, 7.): out["cat", cut] = dict(p=c["p"], f=np.sinh(c["av"]), r=L.score_of(c, cut))
        w = {sm: L.nearby(c["mass"], out["rival", sm]["p"]) for sm in (0, .5, .7)}
        for sm, e in itertools.product((0, .5, .7), (.25, .5, 1)): out["rival+rank", (sm, e)] = dict(out["rival", sm], r=out["rival", sm]["f"]*w[sm]**e)
        return out, c, dup
    A = {k: lists(k) for k in ("tune", "test")}; tr = R["test"][0]
    lab = lambda t: (mag(t["f"][:, 1]) >= 22.5) & (mag(t["f"][:, 1]) < 24)
    for sig in (7, 5):
        base = {k: int((A[k][0]["rival", 0]["f"] >= sig*.93).sum()) for k in A}; best = {}
        def ev(k, key):
            q = A[k][0][key]; i = np.argsort(-q["r"])[:base[k]]; e = dict(p=q["p"][i], f=q["f"][i]); t = R[k][0]; z = np.median((lambda d, j, g: e["f"][j[g]]/t["f"][g, 1])(*(lambda T: T.query(t["p"]))(cKDTree(e["p"])), (t["f"][:, 1] > 25))); e["f"] = e["f"]/z; h, f = match(e, t), chance(e, t); return h, f
        for key in A["tune"][0]:
            h, f = ev("tune", key); g = lab(R["tune"][0]); c = (h[g].mean()-f[g].mean())/(1-f[g].mean())
            if key[0] not in best or c > best[key[0]][0]: best[key[0]] = (c, key)
        print(f"\nlist of {base['test']} sources per 1024 px field (rival at about {sig} sigma); true stars to F555W 24: {(mag(tr['f'][:, 1]) < 24).sum()}"); H = {}
        for nm, (_, key) in dict(best, **{"rival as published": (0, ("rival", 0))}).items():
            h, f = ev("test", key); H[nm] = h*1.-f; line = f"  {nm:19s} set on tune: {key[1]!s:10s}"
            for lo, hi in ((22.5, 24), (22.5, 23), (23, 23.5), (23.5, 24), (24, 24.5)): g = (mag(tr["f"][:, 1]) >= lo) & (mag(tr["f"][:, 1]) < hi); line += f" {lo}-{hi}: {(h[g].mean()-f[g].mean())/(1-f[g].mean()):.3f}"
            print(line)
        g = lab(tr)
        for a, b in (("cat", "mean"), ("cat", "rival"), ("mean", "rival"), ("rival+rank", "rival"), ("rival", "rival as published")): d = (H[a]-H[b])[g]; print(f"    {a} - {b}: {100*d.mean():+.1f} +- {100*d.std()/g.sum()**.5:.1f} points")
    _, c, dup = A["test"]; d, _ = cKDTree(tr["p"][tr["f"][:, 1] > 1.2]).query(c["p"]); print(f"\nnear-duplicate entries merged away: {100*dup:.2f}%\ncalibration (says / is):  "+"  ".join(f"{c['prob'][g].mean():.2f}/{(d[g] < 1.5).mean():.2f} (n{g.sum()})" for lo in np.arange(0, 1, .2) for g in [(c["prob"] >= lo) & (c["prob"] < lo+.2+1e-6)] if g.sum() > 20))
