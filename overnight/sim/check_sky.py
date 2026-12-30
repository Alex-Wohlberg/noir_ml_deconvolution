"""check_sky.py [run]   pass/fail table a-e for the old and the new sky.
`run` first makes the missing simulated fields (8 of 1024x1024 px per recipe, half of them also with planted stars).
Real side: the CHECK half (512 px checkerboard squares not used in the fit); the planted-star test (d) uses the whole frame and was never used in the fit.
RULES, fixed before looking:  a rival's counts within 10% at 10-60 sigma, 15% at 7 (5 reported only);  b matched-filter counts within 10% at 5-60;
c power within 15% in rings centred below .25 cycles/px;  d planted stars 22-24: completeness and scatter within 10%;
e pixel percentiles: mean |ln ratio| of (percentile - median) no worse than the old sky, and median level within 1%."""
from score import *
import subprocess
NEW = {"old": ("starfield", CODE/"m32_starlist.npy", 100), "new": ("new.starfield", HERE/"new/m32_starlist_v2.npy", 200)}; N_F = 8       # first random seed; the fields 100-107 of the first look (list only, F555W sky level still low) are kept as final_new_*
def run(tag):
    mod, lst, s0 = NEW[tag]; SEEDS = [s0+i for i in range(N_F)]; env = {k: v for k, v in os.environ.items() if k != "FAINT"}
    P = [subprocess.Popen([sys.executable, str(HERE/"gen.py"), "final_"+tag, mod, str(lst), ",".join(map(str, SEEDS[i::2])), "plant"], env=env) for i in (0, 1)]; [p.wait() for p in P]
def table(tag, mask, R):
    C = [np.load(CACHE/f"final_{tag}_{s}.npz") for s in range(NEW[tag][2], NEW[tag][2]+N_F)]; C = [{k: c[k] for k in ("v", "b", "o_f435w", "o_f555w")} for c in C]; from unfold import compare
    o = compare(C, mask, R); h = lambda q: np.ones(q.shape[1:], bool)
    for b in BANDS:
        im = rd(FILES[b][0]); y, x = np.indices(im.shape, sparse=True); r = im if mask is None else im[(x//512+y//512) % 2 == mask]; o["pr_"+b] = np.percentile(r, PCT); o["ps_"+b] = np.percentile(np.stack([c["o_"+b] for c in C]), PCT)
    return o
def show(tag, o, R):
    f = lambda v, lim: " ".join(f"{x:5.2f}{' ' if ok else '*'}" for x, ok in zip(v, lim)); res = {}
    print(f"\n######## {tag.upper()} sky  (real / simulated; * = misses its limit)")
    for b in BANDS:
        v = o["rl_"+b]; L = np.array([.1]*6+[.15, 9]); ok = abs(v-1) <= L; res["a", b] = ok.all(); print(f" a {b} rival's counts, cuts {CUTS}:   {f(v, ok)}  -> {'PASS' if ok.all() else 'MISS'}")
    for b in BANDS: v = o["mf_"+b]; ok = abs(v-1) <= .1; res["b", b] = ok.all(); print(f" b {b} matched filter, cuts {MF}: {f(v, ok)}  -> {'PASS' if ok.all() else 'MISS'}")
    for b in BANDS: v = o["psd_"+b][:5]; ok = abs(v-1) <= .15; res["c", b] = ok.all(); print(f" c {b} power, rings .045 .095 .145 .195 .245: {f(v, ok)}  -> {'PASS' if ok.all() else 'MISS'}")
    P = [np.load(CACHE/f"final_{tag}_{s}.npz") for s in range(NEW[tag][2], NEW[tag][2]+N_F)]; P = [(c["pv"], c["v"], c["ptruth"]) for c in P if "pv" in c.files]; Q = [(R[f"v{s}"], R["v"], R[f"t{s}"]) for s in (1, 2, 3, 4)]; good = True
    for cut in (7, 5):
        r, s = ast_table(Q, cut), ast_table(P, cut); print(f" d planted stars, {cut} sigma:  F555W    completeness real / sim (ratio)              scatter real / sim (ratio)")
        for a, b in zip(r[1:5], s[1:5]):
            rc, rs = a[2]/b[2], a[4]/b[4]; ec, es = rc*np.hypot(a[3]/a[2], b[3]/b[2]), rs*np.hypot(a[5]/a[4], b[5]/b[4])*1.0; k = abs(rc-1) <= .1, abs(rs-1) <= .1; good &= all(k)
            print(f"      {a[0]:.1f}-{a[0]+.5:.1f}   {a[2]:.3f} / {b[2]:.3f}  {rc:.2f}+-{ec:.2f}{' ' if k[0] else '*'}          {a[4]:.3f} / {b[4]:.3f}  {rs:.2f}+-{es:.2f}{' ' if k[1] else '*'}   bias {a[6]:+.2f} / {b[6]:+.2f}")
    res["d", "f555w"] = good; print("   ->", "PASS" if good else "MISS")
    for b in BANDS:
        r, s = o["pr_"+b], o["ps_"+b]; q = np.array(PCT) != 50; m = abs(np.log((s-s[3])/(r-r[3]))[q]).mean(); res["e", b] = (m, abs(s[3]/r[3]-1)); print(f" e {b} percentiles {PCT}\n      real {r.round(0)}\n      sim  {s.round(0)}   mean |ln ratio| {m:.3f}, median level off by {100*(s[3]/r[3]-1):+.1f}%")
    return res
if __name__ == "__main__":
    np.set_printoptions(suppress=True, linewidth=200); tags = [t for t in ("old", "new") if (HERE/"new/m32_starlist_v2.npy").exists() or t == "old"]
    if "run" in sys.argv: [run(t) for t in tags]
    R = real_ast()
    for mask, name in ((1, "CHECK HALF"), (0, "FIT HALF")):
        print(f"\n================ {name} ================"); res = {t: show(t, table(t, mask, R), R) for t in tags}
        if len(res) == 2: print("\n e verdict:", {b: "PASS" if res["new"]["e", b][0] <= res["old"]["e", b][0] and res["new"]["e", b][1] <= max(.01, res["old"]["e", b][1]) else "MISS" for b in BANDS}); print(" summary", {t: {k[0]+" "+k[1]: ("PASS" if v else "MISS") for k, v in r.items() if k[0] != "e"} for t, r in res.items()})
