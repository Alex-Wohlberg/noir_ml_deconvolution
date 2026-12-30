"""compare.py: are the stars we miss recoverable? Needs blend_limit.npz. Same field, lists and matching as overnight/2026-12-28_night/ceiling.py (its own code is executed up to the fits)."""
import sys; sys.dont_write_bytecode = True; from pathlib import Path; H = Path(__file__).resolve().parent; C0 = H.parents[1]/"2026-12-28_night/ceiling.py"
src = C0.read_text(); a = src.index("flux = {}"); b = src.index("def desky"); c = src.index("rv = lambda"); d = src.index("e0 = 16"); e = src.index("for nm, (how, N) in {"); __file__ = str(C0); sys.argv = ["x"]
SCORE = src[d:e]; exec(src[:a]+src[b:c]); K = H/"cats_small.npz"
if not K.exists(): s = (net("new_1")+net("base_2"))/2; q = cat(s); rv1 = np.load(MY/"paper_benchmark/cache/rival.npy").astype(float); r = cat(np.stack([rv1, rv1])); np.savez(K, **{"s_"+k: z for k, z in q.items()}, **{"r_"+k: z for k, z in r.items()})
Z = np.load(K); C = {n: {k: Z[f"{n[0]}_{k}"] for k in ("p", "fv", "fb")} for n in ("small x2", "rival")}
exec(SCORE)
L = np.load(H/"blend_limit.npz"); j = L["j"]; iso, pos, eff = L["brighter"][:, :3].T; vj = v[j]; rng = np.random.default_rng(0); U = (vj >= 22.5) & (vj < 24); frac = len(j[vj < 24.7]) and (1003-20)*(512-20)/(P-2*16)**2
for nm, full in (("F555W, 7 sigma", 30471), ("F555W, 5 sigma", 48585)):
    N = int(full*area); print(f"\n{nm}: {N} sources in the field, {int(N*frac)} in the half used here"); H1 = {k: score(c, "v", N)[0][j] for k, c in C.items()}; F1 = {k: score(c, "v", N, 41.3)[0][j] for k, c in C.items()}
    net_ = lambda k, m: 100*(H1[k][m].mean()-F1[k][m].mean())/(1-F1[k][m].mean()); rows = {}
    for lab, q in (("positions given (isolated S/N)", iso), ("light of neighbours unknown", pos), ("light and positions unknown", eff)):
        s = q+rng.normal(size=len(q)); t = np.sort(s)[-int(N*frac)]; rows[lab] = (s >= t); print(f"  best list, {lab:32s} {100*rows[lab][U].mean():.1f}   weakest entry {t:.1f} sigma")
    for k in C: print(f"  {k:43s} {net_(k, U):.1f}")
    m = U & ~H1["small x2"]; print(f"  stars at 22.5-24 missed by small x2: {m.sum()} of {U.sum()}. Their evidence (sigma, neighbours free): "+"  ".join(f"{a}-{b}: {((eff >= a) & (eff < b) & m).sum()}" for a, b in ((0, 2), (2, 4), (4, 6), (6, 8), (8, 10), (10, 15), (15, 99))))
    print("  found by small x2, per bin of evidence:                    "+"  ".join(f"{a}-{b}: {100*H1['small x2'][g].mean():.0f}% of {g.sum()}" for a, b in ((0, 2), (2, 4), (4, 6), (6, 8), (8, 10), (10, 15), (15, 99)) for g in [(eff >= a) & (eff < b) & U]))
for lo, hi in ((22, 22.5), (22.5, 23), (23, 23.5), (23.5, 24)): g = (vj >= lo) & (vj < hi); print(f"{lo}-{hi}: isolated {np.median(iso[g]):.1f}, neighbours' light free {np.median(pos[g]):.1f}, also positions {np.median(eff[g]):.1f} sigma; below 5: {100*(eff[g] < 5).mean():.0f}%")
