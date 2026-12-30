"""cmd_why.py   why the CMD changed shape: star list (both filters -> F555W only) against colours (box -> tied PSF fit). Same data and zero points as cmd_tied.py."""
import re; from pathlib import Path; f = Path("/home/alex/noir_ml/mycode/overnight/2026-12-28_night/cmd_tied.py"); src = f.read_text().split("\ndef draw(")[0]; __file__ = str(f); exec(src)
for a, c in D.items():
    s2, s1 = np.minimum(c["sv"], c["sb"]), c["sv"]; both = s2 >= np.sort(s2)[-26542]; v1 = s1 >= np.sort(s1)[-30471]; y = V[a]; o, n = C[a, "old"], C[a, "new"]
    add, lost = v1 & ~both, both & ~v1; st = lambda k, q: "n %5d  F555W %.2f  colour %.2f (10-90%%: %.2f to %.2f)" % (k.sum(), np.median(y[k]), *np.nanpercentile(q[k], (50, 10, 90)))
    print(f"\n{a}\n  in both lists    {st(both & v1, n)}\n  only in new list {st(add, n)}\n  dropped          {st(lost, n)}")
    for nm, k, q in (("old list, old colours", both, o), ("old list, new colours", both, n), ("new list, old colours", v1, o), ("new list, new colours", v1, n)):
        g = k & np.isfinite(q); F = lambda lo, hi: g & (y >= lo) & (y < hi); print(f"  {nm}: redder than 0.8 at F555W 23-24: {100*(q[F(23, 24)] > .8).mean():4.1f}%; median colour / spread at 22.5-23 {np.median(q[F(22.5, 23)]):.2f}/{mad(q[F(22.5, 23)]):.2f}, 23-23.5 {np.median(q[F(23, 23.5)]):.2f}/{mad(q[F(23, 23.5)]):.2f}, 23.5-24 {np.median(q[F(23.5, 24)]):.2f}/{mad(q[F(23.5, 24)]):.2f}")
    d = (n-o)[v1 & np.isfinite(n-o)]; print(f"  colour change per star, new list: median {np.median(d):+.3f}, spread {mad(d):.3f}; brighter than 22: {mad((n-o)[v1 & np.isfinite(n-o) & (y < 22)]):.3f}")
    e = [np.percentile(y[both & (o > l) & (o < l+.2)], 98) for l in (-.2, 0, .2, .4, .6, .8)]; e2 = [np.percentile(y[v1 & (o > l) & (o < l+.2)], 98) for l in (-.2, 0, .2, .4, .6, .8)]; print("  faint edge (98%) at colour -.1 .1 .3 .5 .7 .9: old list", np.round(e, 2), " new list", np.round(e2, 2))
