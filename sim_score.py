"""
sim_score.py [--ours DIR]

Our solver against the rival's method on the SIMULATED frame, where stars.dat
gives every star. Same detection, matching (1 px, 1 mag) and equal-catalogue-size
rule as ast_score.py; magnitudes are F555W VEGA (= real catalogue mag + 4.55).
The chance level comes from shifting the star list and is divided out. Purity =
share of the catalogue that is a true star (same criteria, not chance-corrected).

If ours wins here but only ties on the real frames, the loss is in how the
simulation differs from the sky. If it ties here too, better training images
alone will not make it win.

  held-out   the part of the two validation blocks no training patch ever touched
  all        whole frame, mostly seen in training: ours is flattered there
"""
import argparse, json
from pathlib import Path
import numpy as np, torch
from scipy.ndimage import maximum_filter, uniform_filter
from scipy.spatial import cKDTree
from benchmark_eval import sky_stats
from red_pnp_deconvolve import TorchNorm
from rl_rival import D, rd
B = ("f435w", "f555w"); C = np.array([(i, j) for i in range(0, 2048, 128) for j in range(0, 2048, 128)]); BINS = np.arange(25.5, 29.5, .5)
held = lambda x, y: ((y < 456) & (x >= 1064) & (x < 1488)) | ((y >= 1080) & (y < 1472) & (x >= 1592))
inner = lambda x, y: (x % 128 >= 4) & (x % 128 < 124) & (y % 128 >= 4) & (y % 128 < 124)

def noise(b):
    d = D/f"m32_simfull_{b}"; o = TorchNorm(json.loads((d/"norm.json").read_text())["observed"]).inverse(torch.from_numpy(np.load(d/"val_observed.npy")).double()).numpy()[:, 0]
    p = rd(f"psf_m32sim_{b}.fits"); p /= p.sum(); return np.array([sky_stats(t)[1] for t in o])/np.sqrt((p**2).sum())

def catalogue(load, sig):
    f, pk = {}, None
    for b in B[::-1]:
        im = load(b); im = im-np.array([sky_stats(t)[0] for t in im])[:, None, None]
        if pk is None: e = np.zeros((128, 128), bool); e[4:-4, 4:-4] = True; pk = np.nonzero((im >= maximum_filter(im, (0, 3, 3))) & (im > 0) & e)
        f[b] = (9*uniform_filter(im, (0, 3, 3)))[pk]
    c = C[pk[0]]; m = -2.5*np.log10(np.clip(f["f555w"], 1e-9, None))
    return dict(p=np.c_[c[:, 1]+pk[2], c[:, 0]+pk[1]].astype(float), v=m, b=-2.5*np.log10(np.clip(f["f435w"], 1e-9, None)), sv=f["f555w"]/sig["f555w"][pk[0]], sb=f["f435w"]/sig["f435w"][pk[0]])

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--ours", nargs="+", default=[]); a = ap.parse_args(); sig = {b: noise(b) for b in B}
    s = np.loadtxt(D/"m32_sim/stars.dat", skiprows=1); px = np.floor(s[:, :2]).astype(int); key = px[:, 1]*2048+px[:, 0]; u, inv = np.unique(key, return_inverse=True)
    T = dict(p=np.c_[u % 2048, u//2048].astype(float)); 
    for k, q in (("b", 2), ("v", 3)): T[k] = -2.5*np.log10(np.bincount(inv, 10**(-.4*s[:, q])))
    g = inner(*T["p"].T); T = {k: x[g] for k, x in T.items()}
    im = lambda f: np.stack([f[i:i+128, j:j+128] for i, j in C]).astype(float)
    cats = {Path(o).name: catalogue(lambda b, o=o: np.load(Path(o)/b/"val_recon.npy").reshape(-1, 128, 128).astype(float), sig) for o in a.ours}
    cats["rival"] = catalogue(lambda b: im(np.load(f"rl_out/sim_{b}.npy")), sig)
    for m, c in cats.items():    # zero points from bright stars
        q = T["v"] < 26; d, j = cKDTree(c["p"][c["sv"] > 15]).query(T["p"][q]); j = np.flatnonzero(c["sv"] > 15)[j]
        for k in "vb": z = np.median((c[k][j]-T[k][q])[d <= 1]); c[k] = c[k]-z; print(f"{m}: zero point {'F555W' if k == 'v' else 'F435W'} {z:+.3f} (n {(d<=1).sum()})")
    def found(c, k, shift=(0, 0)):
        q = np.flatnonzero(k); d, j = cKDTree(c["p"][q]).query(T["p"]+np.array(shift)); j = q[np.minimum(j, len(q)-1)]; return (d <= 1) & (abs(c["v"][j]-T["v"]) < 1), j
    reg = {"held-out": held, "all": lambda x, y: np.ones(len(x), bool)}
    for name, fn in reg.items():
        S = fn(*T["p"].T); I = {m: fn(*c["p"].T) for m, c in cats.items()}
        for mode in ("V-only", "both-band"):
            rk = {m: (c["sv"] if mode == "V-only" else np.minimum(c["sv"], c["sb"])) for m, c in cats.items()}
            for cut in (10, 7, 5):
                n = int((rk["rival"][I["rival"]] >= cut).sum()); print(f"\n=== {name}, {mode}, {n} sources (rival at {cut} sigma)"); R = {}
                for m, c in cats.items():
                    th = np.sort(rk[m][I[m]])[-n]; k = rk[m] >= th; h, j = found(c, k); fl = np.mean([found(c, k, q)[0] for q in ((7, 5), (-6, 8), (9, -7))], 0)
                    qi = np.flatnonzero(k & I[m]); near = cKDTree(T["p"]).query_ball_point(c["p"][qi], 1); ok = np.array([any(abs(T["v"][w]-c["v"][i]) < 1 for w in l) for i, l in zip(qi, near)]); R[m] = (h, fl, j, ok.mean())
                    print(f"  {m:32s} threshold {th:5.1f}  purity {ok.mean():.3f}  ({ok.sum()} real, {(~ok).sum()} false)")
                P = S & (T["v"] >= 27.05) & (T["v"] < 28.55)
                cc = lambda m, q: (R[m][0][q].mean()-R[m][1][q].mean())/(1-R[m][1][q].mean())
                for lo in BINS:
                    q = S & (T["v"] >= lo) & (T["v"] < lo+.5); g = q & np.all([R[m][0] for m in cats], 0)
                    print(f"  {lo:.1f}-{lo+.5:.1f} n {q.sum():5d} | "+" | ".join(f"{m[-14:]} {cc(m, q):.3f}+-{(R[m][0][q].mean()*(1-R[m][0][q].mean())/max(q.sum(),1))**.5:.3f}, colour +-"+(f"{1.4826*np.median(abs((lambda e: e-np.median(e))((cats[m]['b']-cats[m]['v'])[R[m][2][g]]-(T['b']-T['v'])[g]))):.3f}" if g.sum() > 10 else "  -  ") for m in cats))
                for m in cats:
                    if m != "rival": d = (R[m][0]*1.-R["rival"][0])[P]; print(f"  pooled 27.05-28.55 (real 22.5-24): {m} {cc(m,P):.3f}, rival {cc('rival',P):.3f}, difference {cc(m,P)-cc('rival',P):+.3f}+-{d.std()/P.sum()**.5:.3f}")
