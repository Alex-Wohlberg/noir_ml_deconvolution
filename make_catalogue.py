"""
make_catalogue.py            the standard star catalogue of the real M32 frame (F435W, F555W)

Adopted 30 December 2026: the small networks find stars, then the evidence fit
(overnight/2026-12-29_night/evidence2/, frozen) adds blended stars where the
observed pixels ask for one. Stars come out exactly as in the tested method;
this script only names, marks and writes them.

Writes to overnight/product/evidence/: m32_catalogue.csv, summary.txt, cmd.png.
Run from anywhere: overnight/capped.sh 5 PYTHON -B make_catalogue.py
About 1 minute if the fit of the clean frame exists, 9 more if not.
"""
import subprocess, sys; from pathlib import Path
MY = Path(__file__).resolve().parent; E = MY/"overnight/2026-12-29_night/evidence2"; OUT = MY/"overnight/product/evidence"
sys.dont_write_bytecode = True; sys.path.insert(0, str(E))
subprocess.run(["sha256sum", "-c", "--quiet", str(E/"FROZEN.sha256")], cwd=MY, check=True)      # only the tested code and settings
import numpy as np, method as M; from scipy.spatial import cKDTree
S = M.S; NAMES = {"F555W 7 sigma": "v7", "F555W 5 sigma": "v5", "both 7 sigma": "both7", "both 5 sigma": "both5"}
FAINT = 23.0                                                                                 # fainter than this the F435W light is partly inferred from F555W (docs/FINDINGS, section 6)

def build():
    M.fit(0); FR = M.SET["sets"]["dev"]["frames"]
    zp = S.zeros({("n", s): M.base(s) for s in FR}, "n", FR, {s: dict(np.load(M.path(M.which(s)["stars"], s))) for s in FR})      # planted stars of known light, 20-22
    c = M.merge(M.base(0), 0); rk = lambda q, how: q["sv"] if how == "v" else np.minimum(q["sv"], q["sb"]); cut = {n: np.sort(rk(c, how))[-N] for n, (how, N) in M.LISTS.items()}
    # the tests left out 4 px along every 128 px tile border (seams of the diffusion solver). The small networks have no seams: fill the strips with the same cuts, marked
    tested = S.EDGE.copy(); S.EDGE[4:-4, 4:-4] = True; f = M.merge(M.base(0), 0); S.EDGE[:] = tested
    i = np.rint(f["p"]).astype(int).clip(0, S.W-1); f["tested"] = tested[i[:, 1], i[:, 0]]; assert f["tested"].sum() == len(c["v"]) and np.allclose(np.sort(f["sv"][f["tested"]]), np.sort(c["sv"]))
    for n, (how, _) in M.LISTS.items(): f[NAMES[n]] = rk(f, how) >= cut[n]
    k = f["v5"] | f["both5"]; f = {n: v[k] for n, v in f.items()}; f["v"] = f["v"]-zp["v"]; f["b"] = f["b"]-zp["b"]
    d, _ = cKDTree(f["p"][f["added"]]).query(f["p"]); f["shares"] = ~f["added"] & (d <= 3); f["pair"] = np.zeros(len(d), bool); f["pair"][np.array(sorted(cKDTree(f["p"]).query_pairs(1.)), int).ravel()] = True; f["colour"] = f["both5"] & ~f["added"]; f["guessed"] = f["colour"] & (f["v"] > FAINT)
    return {n: v[np.argsort(f["v"], kind="stable")] for n, v in f.items()}, zp

HEAD = """# M32 star catalogue, HST ACS-HRC F435W and F555W. Small networks plus evidence fit (make_catalogue.py)
# x, y: pixels of the observed frame, first pixel = 0. Magnitudes: INSTRUMENTAL scale of this project, about 4.4 mag from the true one; planted-star zero points applied
# sn_*: rank of the entry in units of sigma (for added stars lowered by how well the filter separates them from their neighbours)
# added = 1: star added by the evidence fit. About 4 in 10 of these are not real stars. Their F435W magnitude is left empty on purpose
# shares_light = 1: network star within 3 px of an added one; its light still contains part of the neighbour's (about 0.1 mag too bright at F555W 23-23.5)
# close_pair = 1: another entry within 1 px, always a network star and an added one; may be one star listed twice. For star counts drop the added one
# use_colour = 1: in the 5 sigma list of both filters and not added. colour_partly_guessed = 1: fainter than F555W 23, the F435W light is partly inferred from F555W
# v7 v5 both7 both5: member of the tested lists (F555W 7 and 5 sigma, both filters 7 and 5 sigma)
# tested_area = 0: in the 4 px strips along tile borders, which no test covered (same cuts applied)
"""
def write(f):
    cols = "id,x,y,f555w,f435w,sn_f555w,sn_f435w,evidence,added,shares_light,close_pair,use_colour,colour_partly_guessed,v7,v5,both7,both5,tested_area"; b = lambda q: str(int(q))
    with open(OUT/"m32_catalogue.csv.tmp", "w") as h:
        h.write(HEAD+cols+"\n")
        for i in range(len(f["v"])):
            a = f["added"][i]; h.write(",".join([str(i+1), f"{f['p'][i, 0]:.3f}", f"{f['p'][i, 1]:.3f}", f"{f['v'][i]:.3f}", "" if a or not f["sb"][i] > 0 else f"{f['b'][i]:.3f}", f"{f['sv'][i]:.2f}", f"{f['sb'][i]:.2f}", f"{f['E'][i]:.1f}" if a else "", *(b(f[n][i]) for n in ("added", "shares", "pair", "colour", "guessed", "v7", "v5", "both7", "both5", "tested"))])+"\n")
    (OUT/"m32_catalogue.csv.tmp").replace(OUT/"m32_catalogue.csv")

def figure(f):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    INK, SOFT, GRID, NET, ADD = "#1f1f1e", "#6b6a66", "#e6e5e0", "#257de0", "#f47230"; plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": GRID, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
    fig, (a, h) = plt.subplots(1, 2, figsize=(12, 7.4), width_ratios=(1, 1.15)); k = f["colour"]
    a.scatter((f["b"]-f["v"])[k], f["v"][k], s=2.5, c=NET, alpha=.3, linewidths=0, rasterized=True); a.set_xlim(-.9, 1.6); a.set_ylim(24.6, 18.3); a.axhline(FAINT, color=SOFT, lw=1); a.text(1.57, FAINT-.05, "below: F435W partly inferred", ha="right", fontsize=8.5, color=INK, bbox=dict(fc="#fcfcfb", ec="none", alpha=.85, pad=1.5))
    a.set_xlabel("F435W - F555W"); a.set_ylabel("F555W (instrumental)"); a.set_title(f"Colour-magnitude diagram: {k.sum():,} stars\nadded stars are not drawn", loc="left", fontsize=11)
    e = np.arange(18, 25.01, .25); v = f["v5"]; n0, n1 = (np.histogram(f["v"][v & (f["added"] == t)], e)[0] for t in (False, True)); x = e[:-1]+.125
    h.bar(x, n0, .22, color=NET, label="found by the networks"); h.bar(x, n1, .22, bottom=n0+(n1 > 0)*max(n0+n1)*.004, color=ADD, label="added by the evidence fit"); h.legend(frameon=False, loc="upper left"); h.grid(axis="y", color=GRID, lw=.8); h.set_axisbelow(True)
    h.set_xlabel("F555W (instrumental)"); h.set_ylabel("entries per 0.25 mag"); h.set_title(f"F555W 5 sigma list: {v.sum():,} entries, {(v & f['added']).sum():,} added\nabout 4 in 10 of the added ones are not real stars", loc="left", fontsize=11)
    for q in (a, h): [q.spines[s].set_visible(False) for s in ("top", "right")]; q.tick_params(length=0)
    fig.suptitle("M32, HST ACS-HRC: star catalogue with the evidence fit", x=.01, ha="left", fontsize=13); fig.tight_layout(); fig.savefig(OUT/"cmd.png", dpi=150); plt.close(fig)

def summary(f, zp):
    t = [f"zero points removed: F555W {zp['v']:+.3f}, F435W {zp['b']:+.3f}; fit {M.STAMP[:12]}", f"entries {len(f['v'])}, added {f['added'].sum()}, network stars sharing light with an added one {f['shares'].sum()}, colours usable {f['colour'].sum()} (of these partly guessed {f['guessed'].sum()})"]
    for n, (_, N) in M.LISTS.items():
        q, u = f[NAMES[n]], f["tested"]; assert (q & u).sum() == N, (n, (q & u).sum(), N); A = S.EDGE.sum(); B = (S.W-8)**2-A; t.append(f"{n:14s} tested area {N}, strips {(q & ~u).sum()}; added {(q & f['added']).sum()}; strips / tested area, entries per pixel {(q & ~u).sum()/B/(N/A):.3f}")
    d = cKDTree(f["p"]).query(f["p"], k=2)[0][:, 1]; t.append(f"closest pair {d.min():.2f} px, pairs under 1 px {len(cKDTree(f['p']).query_pairs(1.))}; F555W range {f['v'].min():.2f} to {f['v'].max():.2f}"); (OUT/"summary.txt").write_text("\n".join(t)+"\n"); print("\n".join(t))

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); f, zp = build(); write(f); summary(f, zp); figure(f)
