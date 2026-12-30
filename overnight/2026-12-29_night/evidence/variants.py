"""[FIELD=tune HOW="(...)"] variants.py TAG...: how should added stars be ranked? Scores one saved catalogue (run_sim.py) under several rankings, against the network's own list."""
import os, sys, numpy as np, simscore as Z, evidence as V
FINAL = ("light", .7, 3.); fld = os.environ.get("FIELD", "field"); g = Z.setup(f"paper_benchmark/cache/{fld}.npz"); s = Z.Score(g); im = np.load(Z.W/f"desk_{fld}.npy").astype(float); p0, f0 = V.peaks(im); base = dict(p=p0, fv=f0[:, 1], fb=f0[:, 0]); base = {k: q[f0[:, 1] > 0] for k, q in base.items()}; b0 = s(base); print("network list", s.line(b0), flush=True)
def build(c, how, scale=1., T=0., keepnet=True, extra=None):
    """network peaks as they are + added stars with E > T; how = rank of the added stars"""
    a = c["added"] & (c["E"] > T); fit = c["f"][a, 1]; E = c["E"][a]; r = {"light": fit/881*scale, "E": E*scale, "geo": np.sqrt(fit/881*E)*scale}[how]
    k = (f0[:, 1] > 0); p, fv = p0[k], f0[k, 1]; return dict(p=np.r_[p, np.c_[c["x"], c["y"]][a]], fv=np.r_[fv, fit], fb=np.r_[f0[k, 0], c["f"][a, 0]], rank=np.r_[fv/881, r], added=np.r_[np.zeros(k.sum(), bool), np.ones(a.sum(), bool)])
if __name__ == "__main__":
    for t in sys.argv[1:]:
        c = np.load(Z.W/f"cat_{t}.npz")
        for h in eval(os.environ.get("HOW", "(FINAL,)")): print(t, h, s.line(s(build(c, *h)), b0), flush=True)
