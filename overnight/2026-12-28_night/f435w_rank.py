"""Both-filter lists: does ranking F435W on the SOLVER's light (small network still finds the star and ranks F555W) keep the gain without the guessed F435W?
UNPLANNED, frames 1-4 to choose, 101-108 to repeat (already looked at). mode 'net' = as tested; 'solB' = min(net F555W, solver F435W); 'rivB' = min(net F555W, rival F435W at the star's place)."""
import sys; sys.path.insert(0, "/home/alex/noir_ml/mycode/overnight/hybrid")
import numpy as np, hybrid as H, test as X; from scipy.ndimage import uniform_filter; S = H.S; G = sys.argv[1]; F = (1, 2, 3, 4) if G == "old" else tuple(range(101, 109)); SOL = ("cmd_xb_cross", ("", "_s10", "_s11", "_s12")) if G == "old" else X.ALL4
def one(s):
    sm = S.catalogue(("small", (1, 2)), s); h = H.hybrid(sm, SOL, s, "snap"); g = H.hybrid(sm, SOL, s, "snap", "solver"); rb = 9*uniform_filter(H.mosaic("rival", s, S.B), 3); i = np.rint(sm["p"]).astype(int).clip(0, S.W-1); t = np.array([S.TILE[a, b] for a, b in zip(i[:, 1]//128, i[:, 0]//128)])
    return s, {"net": h, "solB": dict(h, sb=g["sb"]), "rivB": dict(h, sb=rb[i[:, 1], i[:, 0]]*S.MT[S.B]["normalization"]["scale_a"]/S.NO[S.B][t]), "solver": S.catalogue(SOL, s), "rival": S.catalogue("rival", s)}
if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(2) as ex: cat = {(a, s): c for s, d in ex.map(one, (0, *F)) for a, c in d.items()}
    T = H.load(F); arms = ("net", "solB", "rivB", "solver", "rival"); zp = {a: S.zeros(cat, a, F, T) for a in arms}; al = lambda k: np.concatenate([T[s][k] for s in F]); v, col = al("v"), al("b")-al("v"); cell = (al("y")//256).astype(int)*8+(al("x")//256).astype(int); P = (v >= 22.5) & (v < 24)
    for nm in ("both filters, 7 sigma", "both filters, 5 sigma"):
        how, N = S.LISTS[nm]; o = {a: S.score(cat, a, F, T, zp[a], how, N) for a in arms}; d = lambda a, b, m: "%+.1f+-%.1f" % S.jack(lambda q: S.comp(o[a], m & q)-S.comp(o[b], m & q), cell); print(G, nm)
        for a in arms[:4]: print(f"  {a:6s} - rival {d(a, 'rival', P)} | blue {d(a, 'rival', P & (col < .3))} red {d(a, 'rival', P & (col >= .3))} | 23.5-24 {d(a, 'rival', (v >= 23.5) & (v < 24))} | - solver {d(a, 'solver', P)}")
