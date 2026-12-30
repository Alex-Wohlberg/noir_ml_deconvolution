"""Check 5: light and colour of added stars and of network stars beside an addition, against planted truth. Also the light of the pair."""
from lib import *
A = All(); M = {s: merge(A.n[s], added(s)) for s in (0, *FR)}; E = run(M, A.T, "v", 48585, 1.5, 9., A.zp); sel = {"added entry": [], "network entry, addition within 3 px": [], "network entry, no addition near": []}
zb = []
for si, s in enumerate(FR):
    t = A.T[s]; j = E[2][si]; q = np.flatnonzero(M[s]["add"] & (M[s]["sv"] >= E[4])); d = np.full(len(j), 99.); ok = j >= 0; d[ok] = [np.sort(np.hypot(*(M[s]["p"][q]-M[s]["p"][k]).T))[1 if M[s]["add"][k] else 0] for k in j[ok]]
    c = np.load(f"{EV}/work/real_c3_{s}.npz"); n = ~c["added"]; dd, jj = cKDTree(c["start"][n]).query(M[s]["p"]); fv = np.where(M[s]["add"], M[s]["v"], mag(c["f"][n][jj, 1]/SC[1], S.V)); fb = np.where(M[s]["add"], M[s]["b"], mag(c["f"][n][jj, 0]/SC[0], S.B))
    m = (t["v"] > 20) & (t["v"] < 22) & ok; zb.append(np.c_[M[s]["b"][j[m]]-t["b"][m], fv[j[m]]-t["v"][m], fb[j[m]]-t["b"][m]])
    free = (E[1][A.fr == s] == 0) & ok & (t["v"] >= 22) & (t["v"] < 24)
    for nm, k in (("added entry", M[s]["add"][j] & free), ("network entry, addition within 3 px", ~M[s]["add"][j] & (d < 3) & free), ("network entry, no addition near", ~M[s]["add"][j] & (d > 6) & free)):
        i = j[k]; sel[nm].append(np.c_[t["v"][k], M[s]["v"][i]-t["v"][k], M[s]["b"][i]-t["b"][k], fv[i]-t["v"][k], fb[i]-t["b"][k]])
z = np.median(np.concatenate(zb), 0); print("zero points: V", round(A.zp, 3), "B, fitted V, fitted B", z.round(3)); ms = lambda x: f"{np.median(x):+.3f} ({1.4826*np.median(abs(x-np.median(x))):.3f})"
for nm, l in sel.items():
    q = np.concatenate(l)
    for lo in (22, 22.5, 23, 23.5):
        m = (q[:, 0] >= lo) & (q[:, 0] < lo+.5)
        if m.sum() < 15: continue
        isadd = nm == "added entry"; v, b = q[m, 1]-(z[1] if isadd else A.zp), q[m, 2]-(z[2] if isadd else z[0]); r = f"{nm:38s} {lo} n{m.sum():4d} list light: V {ms(v)} B {ms(b)} colour {ms(b-v)}"
        if not isadd: v, b = q[m, 3]-z[1], q[m, 4]-z[2]; r += f" | fitted light: V {ms(v)} B {ms(b)} colour {ms(b-v)}"
        print(r)
