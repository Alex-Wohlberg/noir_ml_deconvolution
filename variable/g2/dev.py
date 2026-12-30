"""dev.py [NAME ...]     development scores of trained networks on NEW simulated fields only: PSF 0.85, 1 and 1.2 times M32's, 2 x 4 fields each, own seeds.
Same functions as variable/score.py. Default networks: G2 blind2 G blind and the existing small ones (M32 size only)."""
import final as X
from final import *
if __name__ == "__main__":
    names = sys.argv[1:] or ["G2", "blind2", "G", "blind"]; C = tuple(DEV); Y = {}
    for g in ("dev_a", "dev_b"): use(g); make_fields(g, C); Y[g] = results(g, [(g, a, c, 1., False) for c in C for a in names]+[(g, a, "dev1.0", 1., False) for a in VS.OLD]+[(g, "G2", "dev1.0", t, False) for t in (.97, 1.03) if "G2" in names], C)
    pair = lambda f: (lambda a, b: ((a[0]+b[0])/2, (a[1]**2+b[1]**2)**.5/2))(*[two(f(Y[g])) for g in Y])            # two independent groups of 4 fields
    for c in C:
        for s in (5, 7):
            print(f"\n{c}, S/N {s} list; list lengths, real and false counts: group a | group b")
            for m in [k[2] for k in Y["dev_a"] if k[:2] == (c, s)]: v = pair(lambda q: VS.comps(q[c, s, m]["q"])); cnt = " | ".join(Y[g][c, s, m]["line"].split("listed")[1].split("scale")[0].strip() for g in Y); print(f"  {m:14s} {v[0]:5.1f} +- {v[1]:.1f}   {cnt}   brightness error {np.mean([Y[g][c, s, m]['bias'] for g in Y]):+.3f} mag")
            for a, b in (("G2", "G"), ("G2", "blind"), ("G2", "blind2"), ("blind2", "blind"), ("G", "blind"), ("G2", "LR"), ("G2", VS.OLD), ("G2", "G2 told x0.97"), ("G2", "G2 told x1.03")):
                if all((c, s, k) in Y["dev_a"] for k in (a, *((b,) if isinstance(b, str) else b))): print(f"    {a} - {b if isinstance(b, str) else 'existing small nets'}: {sh(pair(lambda q: differ(q, c, s, a, b)))}")
