"""
improved_catalogue.py  -  star catalogue from the four existing cross runs (both filters).

  catalogue(s, "A"|"B"|"R1"|"R2")   s = 0 clean frame, 1..4 test frames; recipes are defined in CANDIDATES.md
  python improved_catalogue.py fit FRAME      the PSF fit that recipe B's colours need (a few minutes, 1 GB)
"""
from s14_two import *
import s2_detect
def fit_colours(s):
    """tied PSF fit (tau 0.5) and a free fit (no tie, so no pull toward the average, but noisier) for list B"""
    from tiedfit import fit
    c, _ = two("avg4", s, 6.); n = noise(); x, y = c["p"].T; t = tile_of(np.round(y), np.round(x)); k = c["sv"] > 2.5; z = {"k": k}; q = {V: c["fv"], B: c["fb"]}
    for b in BANDS:
        for nm, ta, ka in (("tied", .5, 0.), ("free", np.inf, .3)): z[f"{b}_{nm}"] = fit(x[k], y[k], q[b][k].astype(float), s, b, [ta], n[b][t[k]], ka)[ta]; print(s, b, nm, int(k.sum()), flush=True)
    np.savez(CACHE/f"fitB_{s}.npz", **z)
def with_fit(c, s, nm="tied"):
    """replace F435W magnitudes by F555W + fitted colour where the fit exists; ranking values stay as they are"""
    z = np.load(CACHE/f"fitB_{s}.npz"); k = z["k"]; g = lambda b: np.clip(z[f"{b}_{nm}"], 1e-3, None); b = c["b"].copy(); fb = c["fb"].copy(); col = -2.5*np.log10(g(B)/g(V))+ZP[B]-ZP[V]; good = (z[f"{B}_{nm}"] > 0) & (z[f"{V}_{nm}"] > 0); i = np.flatnonzero(k); b[i] = c["v"][i]+col; fb[i[~good]] = 0.; return {**c, "b": b, "fb": fb}
def catalogue(s, kind):
    s2_detect._mem.clear()
    if kind == "A": return improved("avg4", s)
    if kind == "B": return with_fit(two("avg4", s, 6.)[0], s)
    if kind == "R1": o = table("rival", s); return cat(o, g13(o, V), g13(o, B), g13(o, V), g13(o, B))
    if kind == "R2": return two("rival", s, 2.5)[0]
    return baseline(kind, s)
if __name__ == "__main__": fit_colours(int(sys.argv[2]))
