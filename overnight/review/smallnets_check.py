"""Reviewer's own scoring of the cached network outputs on simulated sky (no network is run here).
Own peak finder, own one-to-one match (brightest true star chooses first, nearest free entry within rad and dm), chance floor from 4 shifts,
errors from 64 blocks of 128 px. Only the decoding of `cat` (lists.claims/dedupe/score_of) is the main agent's code."""
import sys, numpy as np
sys.path[:0] = ["/home/alex/noir_ml/mycode/overnight/arch_v2", "/home/alex/noir_ml/mycode"]
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter, maximum_filter
import lists as L
O = "/home/alex/noir_ml/mycode/overnight/arch_v2/"; N = 1024; SC, SD = .9224, 881.
mag = lambda s: 23.49-2.5*np.log10(np.maximum(s, 1e-3)/6.46)
def bg(im):
    out = im.copy()
    for i in range(0, N, 128):
        for j in range(0, N, 128):
            v = im[i:i+128, j:j+128].ravel()
            for _ in range(8): m, s = np.median(v), 1.4826*np.median(abs(v-np.median(v))); v = v[abs(v-m) < 3*s+1e-9]
            out[i:i+128, j:j+128] -= np.median(v)
    return out
def pk(im, sm):
    d = gaussian_filter(im, sm) if sm else im; y, x = np.nonzero((d == maximum_filter(d, 3)) & (d > 0)); k = (x > 0) & (y > 0) & (x < N-1) & (y < N-1); y, x = y[k], x[k]
    st = np.stack([np.stack([im[y+a, x+b] for b in (-1, 0, 1)]) for a in (-1, 0, 1)]); w = np.clip(st, 0, None); T = w.sum((0, 1))+1e-9; o = np.array([-1, 0, 1])
    return dict(p=np.c_[x+(w*o[None, :, None]).sum((0, 1))/T, y+(w*o[:, None, None]).sum((0, 1))/T], f=st.sum((0, 1)))
def one2one(c, tp, tf, rad, dm):
    """found flag per true star (brightest chooses first), used flag per entry"""
    n = len(c["p"]); j = cKDTree(c["p"]).query(tp, k=8, distance_upper_bound=rad)[1].tolist(); used = [False]*n; hit = np.zeros(len(tp), bool); mc = mag(c["f"]).tolist(); mt = mag(tf).tolist()
    for i in np.argsort(-tf).tolist():
        for e in j[i]:
            if e == n: break
            if not used[e] and abs(mc[e]-mt[i]) < dm: used[e] = True; hit[i] = True; break
    return hit, np.array(used)
def run(k, sig, cfg, rad=1.5, dm=1.):
    t = np.load(O+f"sim_{k}.npz"); tp, tf = t["p"], t["f"][:, 1]; r = bg(np.load(O+f"sim_rl_f555w_{k}.npy").astype(float)*SC/SD); mean = np.sinh(np.clip(3*np.load(O+f"cache/mean_{k}_4000.npy")[1].astype(float), -6, 9))
    c, _ = L.dedupe(L.claims(np.load(O+f"cache/cat_{k}_4000.npy"))); n = int((pk(r, 0)["f"] >= sig*.93).sum()); out = {}; m = mag(tf); keep = m < 26
    for nm, s in cfg.items():
        if nm.startswith("cat"): q = dict(p=c["p"], f=np.sinh(c["av"]), r=L.score_of(c, s))
        else: q = pk(r if nm.startswith("rival") else mean, s); q["r"] = q["f"]
        i = np.argsort(-q["r"])[:n]; q = dict(p=q["p"][i], f=q["f"][i]); d, j = cKDTree(q["p"]).query(tp); g = (tf > 25) & (d < 1.5); q["f"] = q["f"]/np.median(q["f"][j[g]]/tf[g])
        h, u = one2one(q, tp[keep], tf[keep], rad, dm); fl = np.mean([one2one(q, (tp[keep]+s_) % N, tf[keep], rad, dm)[0] for s_ in ([7, 5], [-9, 4], [5, -11], [-6, -8])], 0); H = np.zeros(len(tp)); F = H.copy(); H[keep] = h; F[keep] = fl; out[nm] = H, F, u, q
    lab = (m >= 22.5) & (m < 24); blk = (tp[:, 0]//128).clip(0, 7)*8+(tp[:, 1]//128).clip(0, 7); return out, m, lab, blk, n, tp, tf
def comp(H, F, g): return (H[g].mean()-F[g].mean())/(1-F[g].mean())
def diff(o, a, b, g, blk):
    f = lambda w: 100*(comp(*o[a][:2], w)-comp(*o[b][:2], w)); jk = np.array([f(g & (blk != i)) for i in range(64)]); return f(g), (63/64*((jk-jk.mean())**2).sum())**.5
if __name__ == "__main__":
    pairs = (("cat", "mean"), ("cat", "rival"), ("mean", "rival"))
    for sig, cfg in ((7, dict(rival=.7, mean=.5, cat=4.)), (5, dict(rival=0, mean=0, cat=4.))):
        for rad, dm in ((1.5, 1.), (1.5, .5), (1., 1.)):
            o, m, lab, blk, n, tp, tf = run("test", sig, cfg, rad, dm); print(f"\n== {sig} sigma, list {n}, match {rad} px {dm} mag, one-to-one; true stars 22.5-24: {lab.sum()}")
            for nm, (H, F, u, q) in o.items():
                print(f"  {nm:6s} 22.5-24 {comp(H, F, lab):.3f} raw {H[lab].mean():.3f} floor {F[lab].mean():.3f} | "+" ".join(f"{a}-{b} {comp(H, F, (m >= a) & (m < b)):.3f}" for a, b in ((20, 22.5), (22.5, 23), (23, 23.5), (23.5, 24), (24, 24.5)))+f" | entries matched {u.sum()} unmatched {(~u).sum()}")
            print("   "+"  ".join(f"{a}-{b} {d:+.1f} +- {e:.1f}" for a, b in pairs for d, e in [diff(o, a, b, lab, blk)]), flush=True)
            if (rad, dm) == (1.5, 1.):
                half = tp[:, 0] < 512; print("  halves of the field (left/right):", {a+"-"+b: [round(diff(o, a, b, lab & h, blk)[0], 1) for h in (half, ~half)] for a, b in pairs})
                for nm, (H, F, u, q) in o.items():
                    d, j = cKDTree(q["p"]).query(tp); dm_ = mag(q["f"][j])-m; line = f"  {nm:6s} listed minus true magnitude, nearest entry within 1.5 px, median/scatter:"
                    for a, b in ((20, 22), (22, 23), (23, 23.5), (23.5, 24)): g = (m >= a) & (m < b) & (d < 1.5); v = dm_[g]; line += f"  {a}-{b} {np.median(v):+.2f}/{1.4826*np.median(abs(v-np.median(v))):.2f}"
                    print(line)
        o, m, lab, blk, *_ = run("test", sig, {f"rival{s}": s for s in (0, .5, .7, .9)} | {f"mean{s}": s for s in (0, .5, .7, .9)} | {f"cat{s}": s for s in (2.5, 4., 5.5)}); print("  other settings, on test, only to show sensitivity:", {a: round(comp(*o[a][:2], lab), 3) for a in o}, flush=True)
