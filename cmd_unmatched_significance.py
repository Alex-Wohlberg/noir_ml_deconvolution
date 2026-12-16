"""
cmd_unmatched_significance.py

Step 5: the project's truth-free go/no-go for fabricated sources -- dchi2
against the OBSERVED noise -- applied to the sources of ours that have NO
counterpart in the rival catalogue.

If fabricated, they should be systematically LOWER significance than our
matched sources AT THE SAME MAGNITUDE.

CAVEAT, stated up front because it bounds the test's power: here
m = const - 1.25*log10(dchi2) holds to a measured 0.4% in slope, so dchi2 and
magnitude are very nearly the SAME variable.  At fixed magnitude the only
residual freedom is the per-patch sigma_obs and flux scale (std 0.165 mag in
F555W, 0.076 in F435W).  The test therefore asks a narrow question: within a
magnitude bin, do the unmatched sources sit at systematically lower dchi2 --
i.e. in noisier neighbourhoods -- than the matched ones.
"""
import io

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import mannwhitneyu

from cmd_cut_fairness import ANA, load, cut, nmad

EDGES = np.arange(19.0, 22.5 + 1e-9, 0.5)


def main():
    fh = io.StringIO()
    for arm in ("joint", "matched"):
        D = load(arm)
        o = cut(D["ours"], 100, 100)
        r = cut(D["rival"], 100, 100)
        # compare over the range where neither catalogue is cut-truncated
        keep = o["m555"] <= 22.0
        o = {k: v[keep] for k, v in o.items()}
        rr = {k: v[r["m555"] <= 22.0] for k, v in r.items()}

        t = cKDTree(np.column_stack([rr["x"], rr["y"]]))
        dd, _ = t.query(np.column_stack([o["x"], o["y"]]), k=1,
                        distance_upper_bound=1.0 + 1e-9)
        m = np.isfinite(dd) & (dd <= 1.0)

        print("=" * 96, file=fh)
        print(f"ARM = {arm}   loose cut 100/100, m555_cat <= 22.0", file=fh)
        print(f"  ours {len(m)}  matched {m.sum()} ({100*m.mean():.2f}%)  "
              f"UNMATCHED {(~m).sum()} ({100*(~m).mean():.2f}%)", file=fh)
        print("=" * 96, file=fh)
        # residual from the m-dchi2 relation: positive = MORE significant than
        # a typical source of this magnitude
        for bnd, dk in (("m435", "db"), ("m555", "dv")):
            A = np.polyfit(np.log10(o[dk]), o[bnd], 1)
            res = np.polyval(A, np.log10(o[dk])) - o[bnd]
            print(f"\n  [{bnd} / {dk}]  significance residual "
                  f"(+ = more significant than typical at this magnitude)",
                  file=fh)
            print(f"    {'bin':>11} {'n_mat':>6} {'n_unm':>6} "
                  f"{'med dchi2 mat':>13} {'med dchi2 unm':>13} {'ratio':>7} "
                  f"{'med resid mat':>13} {'med resid unm':>13} {'p(MWU)':>9}",
                  file=fh)
            for i in range(len(EDGES) - 1):
                s = (o["m555"] >= EDGES[i]) & (o["m555"] < EDGES[i + 1])
                a, b = o[dk][s & m], o[dk][s & ~m]
                ra, rb = res[s & m], res[s & ~m]
                if len(b) < 5 or len(a) < 5:
                    continue
                p = mannwhitneyu(a, b, alternative="two-sided").pvalue
                print(f"    {EDGES[i]:5.2f}-{EDGES[i+1]:5.2f} {len(a):6d} "
                      f"{len(b):6d} {np.median(a):13.1f} {np.median(b):13.1f} "
                      f"{np.median(b)/np.median(a):7.3f} "
                      f"{np.median(ra):+13.4f} {np.median(rb):+13.4f} "
                      f"{p:9.2e}", file=fh)
        # colour / magnitude character of the unmatched set
        print(f"\n  colour: matched median {np.median(o['colour'][m]):+.4f} "
              f"nMAD {nmad(o['colour'][m]):.4f}   |   unmatched median "
              f"{np.median(o['colour'][~m]):+.4f} "
              f"nMAD {nmad(o['colour'][~m]):.4f}", file=fh)
        print(f"  m555:   matched median {np.median(o['m555'][m]):.3f}   "
              f"unmatched median {np.median(o['m555'][~m]):.3f}", file=fh)
        print("", file=fh)

    txt = fh.getvalue()
    (ANA / "unmatched_significance.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
