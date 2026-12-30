"""What the wrong OFFSET does. A: `mean` (trained WITH OFFSET) on simulated sky drawn with OFFSET and with zero, same stars and noise (patch 256).
Simulated sky only. B: old planted frames 1-4, positions of planted stars in the saved images of cross / solo / rival."""
import sys, os; H = "/home/alex/noir_ml/mycode"; sys.path[:0] = [H+"/overnight/review", H+"/overnight/arch_v2", H]; os.chdir(H)
import numpy as np, torch; torch.set_num_threads(2)
import smallnets_check as K, net as M
from scipy.spatial import cKDTree
S = M.S; N = 256; K.N = N; c = torch.load(H+"/overnight/arch_v2/ck_mean_1.pt", weights_only=False); n = M.Net("mean"); n.load_state_dict(c["e"]); n.eval(); OFF0 = S.OFFSET; W = {}
print("A. trained with OFFSET", OFF0)
sf = S.StarField(patch=N, seed=5)
for off in (OFF0, (0., 0.)):
    S.OFFSET = off; sf.gen.manual_seed(505); r = dict(tp=[], tf=[], tb=[], p=[], f=[], b=[], bp=[])
    for k in range(48):
        with torch.no_grad(): o, _, (s, st, _) = sf.scenes(1, plain=True); z = M.flux(n(M.filters(o))[0]).double().numpy()
        qv, qb = (st[1][2]-sf.pad).numpy()-.5, (st[0][2]-sf.pad).numpy()-.5; g = ((qv >= 8) & (qv < N-8)).all(1); d = np.array([k*N, 0]); fv, fb = (st[1][1]/S.SIGMA_DET[1]).numpy(), (st[0][1]/S.SIGMA_DET[0]).numpy()
        r["tp"].append(qv[g]+d); r["tf"].append(fv[g]); r["tb"].append(fb[g]); p = K.pk(z[1], .5); i = ((p["p"] >= 6) & (p["p"] < N-6)).all(1); ix = np.rint(p["p"][i]).astype(int); q = np.pad(z[0], 1); box = sum(q[ix[:, 1]+1+a, ix[:, 0]+1+e] for a in (-1, 0, 1) for e in (-1, 0, 1)); r["p"].append(p["p"][i]+d); r["f"].append(p["f"][i]); r["b"].append(box)
        w = K.pk(z[0], .5); j = w["f"] > 20; dd, jj = cKDTree(w["p"][j]).query(p["p"][i]); ok = (dd < 1.2) & (p["f"][i] > 25); r["bp"].append(w["p"][j][jj[ok]]-p["p"][i][ok])
    W[off] = {k: np.concatenate(v) for k, v in r.items()}
for sig, per in ((7, 8624), (5, 12864)):
    o = {}
    for off, r in W.items():
        L = int(per*len(W[off]["tf"])*0+per*48*(N-16)**2/1024**2); i = np.argsort(-r["f"])[:L]; q = dict(p=r["p"][i], f=r["f"][i]); d, j = cKDTree(q["p"]).query(r["tp"]); g = (r["tf"] > 25) & (d < 1); q["f"] = q["f"]/np.median(q["f"][j[g]]/r["tf"][g]); H_ = np.zeros(len(d)); m = K.mag(r["tf"]); keep = m < 26; H_[keep] = K.one2one(q, r["tp"][keep], r["tf"][keep], 1.5, 1.)[0]; o[off] = H_; bb = r["b"][i][j]; ok = (d < 1) & (m < 24)
        cm = -2.5*np.log10(np.clip(bb, 1e-3, None)/np.clip(q["f"][j], 1e-3, None))+2.5*np.log10(r["tb"]/r["tf"]); print(f"  {sig} sigma list, sky offset {off}: found 22.5-24 {H_[(m >= 22.5) & (m < 24)].mean():.4f}; colour error median/scatter "+"  ".join(f"{a}-{b} {np.median(cm[g]):+.3f}/{1.4826*np.median(abs(cm[g]-np.median(cm[g]))):.3f}" for a, b in ((21, 22.5), (22.5, 23), (23, 23.5)) for g in [ok & (m >= a) & (m < b) & (H_ > 0)])+f"; output F435W-F555W {r['bp'].mean(0).round(3)}")
    a, b = o[OFF0], o[(0., 0.)]; m = K.mag(W[OFF0]["tf"]); g = (m >= 22.5) & (m < 24); x = 100*(a-b)[g]; print(f"    matched offset minus real-like zero offset: {x.mean():+.2f} +- {x.std()/g.sum()**.5:.2f} points (n {g.sum()})")
print("\nB. planted frames 1-4 (already used): measured minus true position of planted stars F555W 21-22.5, median x, y")
import json
from rl_rival import D
K.N = 2048; R = "/home/alex/noir_ml/results/cmd_fullframe/"; CO = json.loads((D/"m32_fullj_sc_f555w/meta.json").read_text())["corners"]
def whole(p): t = np.load(p).reshape(-1, 128, 128); o = np.zeros((2048, 2048)); [o.__setitem__((slice(i, i+128), slice(j, j+128)), q) for q, (i, j) in zip(t, CO)]; return o
for nm in ("cmd_xb_cross", "cmd_xb_solo", "rival"):
    for b in ("f435w", "f555w"):
        e = []
        for s in (1, 2, 3, 4):
            t = np.load(D/f"m32_ast/ast{s}_stars.npz"); g = (t["v"] < 22.5); im = np.load(f"rl_out/ast{s}_{b}.npy").astype(float) if nm == "rival" else whole(R+f"{nm}_ast{s}/{b}/val_recon.npy"); p = K.pk(im-np.median(im), 0); p = p["p"][p["f"] > np.percentile(p["f"], 60)]; xy = np.c_[t["x"], t["y"]][g]; d, j = cKDTree(p).query(xy); k = d < 1; e.append((p[j]-xy)[k])
        e = np.concatenate(e); print(f"  {nm:14s} {b}", np.median(e, 0).round(3), "+-", (1.25*e.std(0)/len(e)**.5).round(3), len(e))
