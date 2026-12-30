"""simpurity.py SEED...: how many entries of the WHOLE list are not stars, on simulated fields with the real frame's PSF errors, fitted with the frozen settings. List lengths: a quarter of the real ones (1024 px, same tile borders left out)."""
from myscore import *
import sys; V = M.V; SD = V.SD; AL = V.alone(M.SET["fit"]); ED = np.arange(1024) % 128; ED = (ED < 4) | (ED >= 124)
def lists(sd, k):
    im = np.load(HERE/f"sim/net_{sd}_{k}.npy"); p, f = V.peaks(im); g = f[:, 1] > 0; p, f = p[g], f[g]; c = np.load(HERE/f"sim/cat_{sd}_{k}.npz"); assert str(c["stamp"]) == M.STAMP; a = c["added"]; q = M.SET["rank"]["q"]; r = np.r_[f/SD, q*c["f"][a]/SD*np.minimum(1, AL/np.maximum(c["sig"][a], 1e-9))]
    P = np.r_[p, np.c_[c["x"], c["y"]][a]]; L = np.r_[f, c["f"][a]]; i = np.rint(P).astype(int).clip(0, 1023); e = ~ED[i[:, 0]] & ~ED[i[:, 1]]; ad = np.r_[np.zeros(len(p), bool), np.ones(a.sum(), bool)]; return P[e], L[e], r[e], ad[e]
res = {}
for k in ("exact", "half", "none"):
    for sd in sys.argv[1:]:
        F = np.load(HERE/f"sim/f{sd}.npz"); T, tv = np.c_[F["x"], F["y"]], F["v"]; P, L, r, ad = lists(sd, k); m = -2.5*np.log10(np.clip(L[:, 1], 1e-9, None)); b = (tv > 20) & (tv < 22); q = np.flatnonzero(~ad & (r[:, 1] > 10)); d_, j = cKDTree(P[q]).query(T[b]); m -= np.median((m[q[j]]-tv[b])[d_ < 1]); col = -2.5*np.log10(np.clip(L[:, 0], 1e-9, None)/np.clip(L[:, 1], 1e-9, None)); wild = abs(col-np.median(col[~ad & (r[:, 1] > 5)])) > 1
        for n, N in (("V7", 30471//4), ("V5", 48585//4)):
            A = {}
            for a, mask in (("network", ~ad), ("E", np.ones(len(ad), bool))): rr = np.where(mask, r[:, 1], -1); A[a] = rr >= np.sort(rr)[-N]
            line = []
            for lim in (25.5, 26.5):
                t = tv < lim; bad = {}
                for a, l in A.items():
                    i = np.flatnonzero(l); o = pairs(T[t], tv[t], P[i], m[i], 1.5, 1.); un = np.ones(len(i), bool); un[o[o >= 0]] = False; free = o < 0       # chance: unmatched entries moved 6-9 px against the stars nobody claimed
                    rng = np.random.default_rng(3); w = rng.uniform(0, 2*np.pi, len(i)); R = rng.uniform(6, 9, len(i)); s = P[i]+np.c_[R*np.cos(w), R*np.sin(w)]; ch = (pairs(T[t][free], tv[t][free], s, m[i], 1.5, 1.) >= 0).sum()/len(i); bad[a] = (un.sum(), un.sum()/(1-ch), un[ad[i]].sum(), ad[i].sum(), ch); 
                    if a == "network": gone = l & ~A["E"]; g = np.zeros(len(ad), bool); g[i[un]] = True; ud = (g & gone).sum(), gone.sum()
                    else: g = np.zeros(len(ad), bool); g[i[un]] = True; oc = wild[l & ad].mean()
                line.append(bad); res.setdefault((k, n, lim), []).append((bad["network"], bad["E"], ud)); print(f"{k} {sd} {n} of {N}, stars < {lim}: not matched: network {bad['network'][0]} (chance corrected {bad['network'][1]:.0f}), Method E {bad['E'][0]} ({bad['E'][1]:.0f}); additions {bad['E'][3]}, of these not matched {bad['E'][2]} ({100*bad['E'][2]/max(bad['E'][3], 1):.0f}%); displaced {ud[1]}, not matched {ud[0]} ({100*ud[0]/max(ud[1], 1):.0f}%); chance {bad['E'][4]:.3f}; off-colour additions {100*oc:.1f}%", flush=True)
