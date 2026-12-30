"""simrank.py: how to rank added stars, decided on the two simulated fields (field, tune). Rank of filter b = q x light/SD_b x u_b^p with u_b = (error of an isolated star's light)/(error of this star's light), both with neighbours
and the other filter free: u = 1 isolated, small in a blend that the filter cannot separate. q = 1, p = 1 is the filter's own significance, expressed as the S/N an isolated star would have. q .7, p 0 was round 1."""
import sys, numpy as np, simscore as Z, evidence as V
LEN = {"V7": ("v", 30471), "V5": ("v", 48585), "VB7": ("vb", 17527), "VB5": ("vb", 26542)}; AL = V.alone({}); EDGE = lambda p: np.ones(len(p), bool)
def ranks(f, sig, q, p): return q*f/V.SD*np.minimum(1, AL/np.maximum(sig, 1e-9))**p
if __name__ == "__main__":
    out = {}
    for fld in ("field", "tune"):
        g = Z.setup(f"paper_benchmark/cache/{fld}.npz"); s = Z.Score(g); im = np.load(Z.W/f"desk_{fld}.npy").astype(float); p0, f0 = V.peaks(im); k = f0[:, 1] > 0; p0, f0 = p0[k], f0[k]; c = np.load(Z.W/f"cat_{fld}.npz"); a = c["added"]; v = s.v; I = g["I"]; R = {"22.5-24": s.U, "close": s.close, "21-25": I & (v >= 21) & (v < 25), "24-25": I & (v >= 24) & (v < 25)}
        def score(q, p):
            r = np.r_[f0/V.SD, ranks(c["f"][a], c["sig"][a], q, p) if q else np.zeros((a.sum(), 2))]; P = np.r_[p0, np.c_[c["x"], c["y"]][a]]; F = np.r_[f0, c["f"][a]]; ad = np.r_[np.zeros(len(p0), bool), np.ones(a.sum(), bool)]; o = {}
            for n, (how, N) in LEN.items(): C = dict(p=P, fv=F[:, 1], fb=F[:, 0], rank=r[:, 1] if how == "v" else r.min(1)); m = int(N*g["area"]); h, th = g["score"](C, how, m); f, _ = g["score"](C, how, m, 41.3); L = g["ins"](P) & (C["rank"] >= th); d, _ = s.lim.query(P[L]); o[n] = h, f, int((d > 1.5).sum()), int(ad[L].sum()), int((d[ad[L]] > 1.5).sum())
            return o
        b = score(0, 0); print(fld, "network list:", " | ".join(f"{n} "+" ".join(f"{k} {s.comp(*b[n][:2], m):.1f}" for k, m in R.items())+f" empty {b[n][2]}" for n in LEN))
        for q, p in eval(sys.argv[1]) if len(sys.argv) > 1 else ((.7, 0), (.7, .5), (1, .5), (.7, 1), (.85, 1), (1, 1)):
            e = score(q, p); print(f"{fld} q {q} p {p}: "+" | ".join(f"{n} "+" ".join(f"{s.comp(*e[n][:2], m)-s.comp(*b[n][:2], m):+.1f}" for m in R.values())+f" added {e[n][3]} empty {e[n][2]}" for n in LEN), flush=True)
    print("order: 22.5-24, close, 21-25, 24-25")
