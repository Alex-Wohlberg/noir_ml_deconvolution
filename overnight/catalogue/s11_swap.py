"""Clean frame: which sources does the improved detection swap in and out at equal size, and does independent evidence support them?
Support = the other method (rival for ours, avg4 for the rival) has a source above 3 sigma within 1 px, or the solo network does (one filter only, so
independent of the other filter); chance rate from the same positions shifted by 7 px."""
from feats import *
def g13(o, b): q = o["s"+b] > 30; return o["w1.3"+b]*np.median(o["s"+b][q]/o["w1.3"+b][q])
def improved(m, s): o = table(m, s); q = {b: .5*(o["s"+b]+g13(o, b)) for b in BANDS}; return cat(o, q[V], q[B], q[V], q[B])
def main():
    oth = {k: baseline(k, 0) for k in ("rival", "avg4", "solo")}; rng = np.random.default_rng(0)
    def sup(p, c, cut=3., r=1.):
        t = cKDTree(c["p"][c["sv"] > cut]); a = (t.query(p)[0] <= r).mean(); f = np.mean([(t.query(p+7*np.array([np.cos(h), np.sin(h)]))[0] <= r).mean() for h in np.arange(0, 6.28, .8)]); return f"{a:.3f} (chance {f:.2f}, net {(a-f)/(1-f):.3f})"
    for m in ("avg4", "rival"):
        a, b = oth[m], improved(m, 0)
        for nm in ("V", "both"):
            n = SIZES[nm][1]; A_ = {k: v[RANK[nm](a) >= np.sort(RANK[nm](a))[-n]] for k, v in a.items()}; B_ = {k: v[RANK[nm](b) >= np.sort(RANK[nm](b))[-n]] for k, v in b.items()}
            i = cKDTree(A_["p"]).query(B_["p"])[0] > 1.2; j = cKDTree(B_["p"]).query(A_["p"])[0] > 1.2; print(f"{m} {nm} N={n}: in {i.sum()}  out {j.sum()}; median F555W in {np.median(B_['v'][i]):.2f} out {np.median(A_['v'][j]):.2f}")
            for k in oth:
                if k != m: print(f"    supported by {k:5s}: in {sup(B_['p'][i], oth[k])}  out {sup(A_['p'][j], oth[k])}  whole list {sup(B_['p'], oth[k])}")
            nn = lambda c: (cKDTree(c["p"]).query(c["p"], 2)[0][:, 1] < 2).mean(); print(f"    list members with a neighbour closer than 2 px: plain {nn(A_):.3f}, improved {nn(B_):.3f}; swapped-out ones whose nearest kept source is within 2.5 px {(cKDTree(B_['p']).query(A_['p'][j])[0] < 2.5).mean():.2f}")
if __name__ == "__main__": main()
