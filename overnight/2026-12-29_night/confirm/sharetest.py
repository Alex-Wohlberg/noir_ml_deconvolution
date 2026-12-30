"""sharetest.py: is real-frame method 2 (shares) fair to additions and to displaced entries? Simulated fields, where the answer is known. Stars spread evenly in brightness are imitated by weighting every true star with 1/(number of stars per half magnitude)."""
import sys; seeds = sys.argv[1:]; sys.argv = sys.argv[:1]; src = open("/home/alex/noir_ml/mycode/overnight/2026-12-29_night/confirm/simpurity.py").read(); exec(src[:src.index("res = {}")])
for k in ("exact", "half"):
    for sd in seeds:
        F = np.load(HERE/f"sim/f{sd}.npz"); T, tv = np.c_[F["x"], F["y"]], F["v"]; P, L, r, ad = lists(sd, k); m = -2.5*np.log10(np.clip(L[:, 1], 1e-9, None)); b = (tv > 20) & (tv < 22); q = np.flatnonzero(~ad & (r[:, 1] > 10)); d_, j = cKDTree(P[q]).query(T[b]); m -= np.median((m[q[j]]-tv[b])[d_ < 1]); t = tv < 25; N = 48585//4; A = {}
        for a, mask in (("network", ~ad), ("E", np.ones(len(ad), bool))): rr = np.where(mask, r[:, 1], -1); A[a] = rr >= np.sort(rr)[-N]
        for a, c, s in (("E", "additions", A["E"] & ad), ("network", "displaced", A["network"] & ~A["E"])):
            i = np.flatnonzero(A[a]); o = pairs(T[t], tv[t], P[i], m[i], 1.5, 1.); h = o >= 0; e = i[o[h]]; tvh = tv[t][h]; w = 1/np.histogram(tvh*0+tvh, np.r_[0, 21:25.1:.5])[0][np.digitize(tvh, np.r_[21:25:.5])].clip(1); w = 1/np.histogram(tv[t], np.r_[0, 21:25.1:.5])[0][np.digitize(tvh, np.r_[21:25:.5])].clip(1); ex = 0
            for l in np.arange(21, 25, .5):
                u = A[a] & (m >= l) & (m < l+.5); z = (m[e] >= l) & (m[e] < l+.5)
                if u.any() and z.any(): ex += (s[u].mean()-(w*s[e])[z].sum()/w[z].sum())*u.sum()
            tr = np.zeros(len(P), bool); tr[e] = True; print(k, sd, c, s.sum(), "truly not a star < 25:", (s & ~tr).sum(), f"| share method says {ex:.0f}")
