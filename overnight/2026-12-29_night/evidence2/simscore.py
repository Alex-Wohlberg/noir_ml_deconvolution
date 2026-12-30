"""simscore.py: the simulated field with ceiling.py's own list maker, matcher and chance correction (its source is executed, not copied)."""
import sys; sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
W = Path(__file__).resolve().parent/"work"; W.mkdir(exist_ok=True); C0 = Path(__file__).resolve().parents[2]/"2026-12-28_night/ceiling.py"
def setup(field="paper_benchmark/cache/field.npz"):
    src = C0.read_text(); a, b, c, d, e = (src.index(t) for t in ("flux = {}", "def desky", "rv = lambda", "e0 = 16", "for nm, (how, N) in {")); g = {"__file__": str(C0), "__name__": "ceil"}; old = sys.argv; sys.argv = ["x", field]
    sc = src[d:e]; assert sc.count('sn = c["fv"]/SD[1] if') == 1; exec(src[:a]+src[b:c]+sc.replace('sn = c["fv"]/SD[1] if', 'sn = c["rank"] if "rank" in c else c["fv"]/SD[1] if'), g); sys.argv = old; g["I"] = g["ins"](g["T"]); return g
def netimage(g, tag="field"):
    f = W/f"net_{tag}.npy"
    if not f.exists(): np.save(f, ((g["net"]("new_1")+g["net"]("base_2"))/2).astype(np.float32))
    return np.load(f).astype(float)
def dsk(g, im): return np.stack([g["desky"](im[0]), g["desky"](im[1])])
LISTS = {"7s": 30471, "5s": 48585}
class Score:
    def __init__(s, g):
        from scipy.spatial import cKDTree
        s.g, s.v = g, g["v"]; k = np.flatnonzero(s.v < 24.6); d, _ = cKDTree(g["T"][k]).query(g["T"], k=2); s.nn = np.where(s.v < 24.6, d[:, 1], d[:, 0]); s.U = g["I"] & (s.v >= 22.5) & (s.v < 24); s.close = s.U & (s.nn < 3); s.lim = cKDTree(g["T"][s.v < 25.5]); s.cell = (g["y"]//256).astype(int)*8+(g["x"]//256).astype(int)
    def __call__(s, c):
        """-> {list: (hit, chance hit, no-star entries, added entries in the list)}; c: p, fv, fb (light used for rank and for the 1 mag check), added"""
        o = {}
        for nm, N in LISTS.items():
            n = int(N*s.g["area"]); h, th = s.g["score"](c, "v", n); f, _ = s.g["score"](c, "v", n, 41.3); k = s.g["ins"](c["p"]) & ((c["rank"] if "rank" in c else c["fv"]/s.g["SD"][1]) >= th); d, _ = s.lim.query(c["p"][k]); o[nm] = h, f, int((d > 1.5).sum()), int(c["added"][k].sum()) if "added" in c else 0
        return o
    comp = staticmethod(lambda h, f, m: 100*(h[m].mean()-f[m].mean())/(1-f[m].mean()))
    def line(s, o, base=None):
        t = []
        for nm in LISTS:
            h, f, bad, na = o[nm]; q = f"{nm}: {s.comp(h, f, s.U):.1f} close {s.comp(h, f, s.close):.1f} empty {bad} added {na}"
            if base: 
                for m, l in ((s.U, "gain"), (s.close, "close")): D = lambda k: s.comp(h, f, m & k)-s.comp(*base[nm][:2], m & k); u = np.unique(s.cell[m]); j = np.array([D(s.cell != c) for c in u]); q += f" {l} {D(np.ones(len(m), bool)):+.1f}+-{((len(u)-1)/len(u)*((j-j.mean())**2).sum())**.5:.1f}"
            t.append(q)
        return " | ".join(t)
if __name__ == "__main__":
    g = setup(); im = netimage(g); s = Score(g); c = g["cat"](im); print("small x2", s.line(s(c)), "| stars", s.U.sum(), "close", s.close.sum()); sn = c["fv"]/g["SD"][1]; print("peaks", len(sn), {t: int((sn > t).sum()) for t in (.3, .5, .7, 1, 1.5, 2, 3)}, "tune field stars", np.load(g["MY"]/"paper_benchmark/cache/tune.npz")["obs"].shape)
