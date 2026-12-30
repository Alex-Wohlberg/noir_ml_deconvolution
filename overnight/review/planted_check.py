"""New planted frames 101-108: star tables and pixel sanity only (no detection, no scores)."""
import sys, os; H = "/home/alex/noir_ml/mycode"; sys.path[:0] = [H]; os.chdir(H)
import numpy as np, json
from rl_rival import D, FILES, rd
import ast_make as A
L = np.load(H+"/overnight/sim/new/m32_starlist_v2.npy"); LC, LV = L[:, 0]-L[:, 1], L[:, 1]; T = {s: dict(np.load(D/f"m32_ast/ast{s}_stars.npz")) for s in range(101, 109)}; C = {b: rd(FILES[b][0]) for b in A.BANDS}
for s, t in T.items(): print(s, len(t["v"]), "V", round(t["v"].min(), 2), round(t["v"].max(), 2), "| share 19-21 %.3f 21-22 %.3f"%(np.mean(t["v"] < 21), np.mean((t["v"] >= 21) & (t["v"] < 22))), "| 22.5-24:", int(((t["v"] >= 22.5) & (t["v"] < 24)).sum()), "| 19-20:", int((t["v"] < 20).sum()))
v = np.concatenate([t["v"] for t in T.values()]); c = np.concatenate([t["b"]-t["v"] for t in T.values()]); fv = np.concatenate([t["fv"] for t in T.values()]); fb = np.concatenate([t["fb"] for t in T.values()])
print("flat in 22-24.5, counts per half mag:", np.histogram(v, np.arange(22, 24.6, .5))[0]); print("magnitude <-> flux, max error", np.abs(np.diff([np.ptp(-2.5*np.log10(fv)-v), 0])).max().round(6), np.ptp(-2.5*np.log10(fb)-(v+c)).round(6))
for lo in np.arange(19, 24.5, .5):
    a, b = c[(v >= lo) & (v < lo+.5)], np.clip(LC[(LV >= lo) & (LV < lo+.5)], -.6, 1.6); print(f"  colours {lo}: planted n{len(a)} 10/50/90% {np.percentile(a, [10, 50, 90]).round(2)}   list n{len(b)} {np.percentile(b, [10, 50, 90]).round(2)}")
xy = {s: np.c_[t["x"], t["y"]] for s, t in T.items()}; old = [np.c_[t["x"], t["y"]] for t in (np.load(D/f"m32_ast/ast{s}_stars.npz") for s in (1, 2, 3, 4))]
from scipy.spatial import cKDTree
print("closest pair inside a frame", round(min(cKDTree(q).query(q, k=2)[0][:, 1].min() for q in xy.values()), 1), "px; same star within 1 px of one in another new frame (share)", round(np.mean([(cKDTree(xy[a]).query(xy[b])[0] < 1).mean() for a in xy for b in xy if a != b]), 4), "; identical magnitudes between frames", any(np.array_equal(T[a]["v"][:50], T[b]["v"][:50]) for a in T for b in T if a < b), "; within 1 px of an old planted star", round(np.mean([(cKDTree(o).query(q)[0] < 1).mean() for o in old for q in xy.values()]), 4))
for s in (101, 104, 108):
    t = T[s]
    for b, k in (("f435w", "fb"), ("f555w", "fv")):
        im = rd(D/f"m32_ast/ast{s}_{b}.fits"); r = im-C[b]; m = A.render(b, t["x"], t["y"], t[k]); z = r-m; q = m > 200; print(s, b, "finite", np.isfinite(im).all(), "| added light / planted light %.4f"%(r.sum()/t[k].sum()), "| rest: mean %.3f, variance per planted count where > 200: %.2f"%(z.mean(), (z[q]**2).sum()/m[q].sum()), "| untouched pixels changed by at most %.3g"%abs(z[m < 1e-3*m.max()/100]).max())
for s in T:
    for b in A.BANDS:
        d, d0 = D/f"m32_fullj_sc_ast{s}_{b}", D/f"m32_fullj_sc_{b}"; o, o0 = np.load(d/"val_observed.npy", mmap_mode="r"), np.load(d0/"val_observed.npy", mmap_mode="r"); m, m0 = json.loads((d/"meta.json").read_text()), json.loads((d0/"meta.json").read_text()); assert o.shape == o0.shape and np.isfinite(o).all() and (d/"norm.json").read_bytes() == (d0/"norm.json").read_bytes() and m["normalization"] == m0["normalization"] and m["corners"] == m0["corners"], (s, b)
print("tiles: shape, normalisation, corners equal the clean set for all 16 folders")
