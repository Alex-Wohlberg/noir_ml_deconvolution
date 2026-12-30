"""ab_score.py [SEEDS]   old-sky against new-sky training at equal list size.
Primary number, fixed before any result: REAL frame, planted stars F555W 22.5-24, 1.5 px and 1 mag, lists as long as the rival's at 7 and 5 sigma."""
from score import *
import torch, ab_net as M; torch.set_num_threads(1); seeds = [int(s) for s in (sys.argv[1] if len(sys.argv) > 1 else "1").split(",")]; R = real_ast(); SD = M.S0.SIGMA_DET
def load(arm, s): c = torch.load(CACHE/f"ab_{arm}_{s}.pt", weights_only=False); n = M.Net(); n.load_state_dict(c["e"]); return n.eval(), c["k"]
@torch.no_grad()
def apply(n, raw):
    x = M.filters(torch.tensor(np.stack([A[b]*(raw[b]-MED[b])+TGT[b] for b in BANDS]), dtype=torch.float32)[None]); H = x.shape[-2]; o = []
    for i in range(0, H, 256): a, e = max(0, i-24), min(H, i+280); o.append(M.flux(n(x[:, :, a:e]))[0, 1, i-a:i-a+256])
    return (torch.cat(o)*SD[1]/M.S0.SCALE[1]).numpy()
def cached(tag, f):
    p = CACHE/f"abcat_{tag}.npy"
    if not p.exists(): np.save(p, f())
    return np.load(p)
cut = lambda cat, n: np.sort(cat[:, 2])[-n]/SIG["f555w"]
def rec(p, c, st, thr, r): h, f, e, z = recover(p, c, st, thr, r); return h, f, e
ob = {s: {b: rd(D/f"m32_ast/ast{s}_{b}.fits" if s else FILES[b][0]) for b in BANDS} for s in (0,)}; N = {k: int((R["v"][:, 2] > k*SIG["f555w"]).sum()) for k in (7, 5)}
cats = {("rival", s): R[f"v{s or ''}"] for s in range(5)}; arms = []
for sd in seeds:
    for arm in (("old", "new", "lvl") if (CACHE/f"ab_lvl_{sd}.pt").exists() else ("old", "new")):
        n, k = load(arm, sd); arms.append(f"{arm}{sd}"); print(arm, sd, "steps", k, flush=True)
        for s in range(5): raw = ob[0] if not s else {b: rd(D/f"m32_ast/ast{s}_{b}.fits") for b in BANDS}; cats[f"{arm}{sd}", s] = cached(f"{arm}{sd}_{k}_{s}", lambda: detect(apply(n, raw)))
T = {s: R[f"t{s}"] for s in (1, 2, 3, 4)}; v = np.concatenate([T[s][:, 2] for s in T])
for k in (7, 5):
    for r in (1.5, 1.):
        H = {}
        for m in ["rival"]+arms: th = cut(cats[m, 0], N[k]); q = [rec(cats[m, s], cats[m, 0], T[s], th, r) for s in T]; H[m] = [np.concatenate([a[i] for a in q]) for i in range(3)]
        print(f"\nREAL frame, planted stars, list of {N[k]} (rival {k} sigma), {r} px")
        for lo, hi in ((22.5, 24), (22.5, 23), (23, 23.5), (23.5, 24), (24, 24.5)):
            g = (v >= lo) & (v < hi); com = {m: (H[m][0][g].mean()-H[m][1][g].mean())/(1-H[m][1][g].mean()) for m in H}; sc = {m: 1.4826*np.median(abs((e := H[m][2][g & H[m][0]])-np.median(e))) for m in H}
            line = f"  {lo}-{hi}: "+"  ".join(f"{m} {com[m]:.3f} (scatter {sc[m]:.3f})" for m in H)
            for a, b in (("new", "old"), ("lvl", "old"), ("new", "lvl"), ("new", "rival")):
                ss = [s for s in seeds if f"{a}{s}" in H and (b == "rival" or f"{b}{s}" in H)]; net = lambda m: H[m][0][g]*1.-H[m][1][g]
                if ss: dm = np.mean([net(f"{a}{s}")-net(b if b == "rival" else f"{b}{s}") for s in ss], 0); line += f"   {a} - {b} {100*dm.mean():+.1f} +- {100*dm.std()/g.sum()**.5:.1f}"
            print(line)
