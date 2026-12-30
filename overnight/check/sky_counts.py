"""Independent check of the new simulated sky. Counts peaks and their colours in the OBSERVED frames, real against simulated, old and new star list.
Peak finder and cuts are mine (Gaussian 1 px minus 4 px); only the generators and the real files are shared with the agent."""
import sys, importlib.util, numpy as np, torch
from scipy.ndimage import gaussian_filter, maximum_filter, shift
torch.set_num_threads(2); H = "/home/alex/noir_ml/mycode/"; sys.path.insert(0, H)
from rl_rival import FILES, rd
def load(p, n): s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); sys.modules[n] = m; s.loader.exec_module(m); return m
O, W = load(H+"starfield.py", "sf_old"), load(H+"overnight/sim/new/starfield.py", "sf_new"); B = ("f435w", "f555w")
def real():
    r = []
    for b in (0, 1): x = rd(FILES[B[b]][0]).astype(float)*O.SCALE[b]; r.append(x)
    r = np.stack(r)[:, :2048, :2048]; return r.reshape(2, 8, 256, 8, 256).transpose(1, 3, 0, 2, 4).reshape(64, 2, 256, 256)
def sim(M, seeds=6):
    g = M.StarField(patch=256, seed=0); out = []
    for s in range(seeds): g.gen.manual_seed(900+s); out.append(g.scenes(8, plain=True)[0].numpy())
    return np.concatenate(out)
def meas(T):
    cnt, col, pw = [], [], []
    for t in T:
        d = [gaussian_filter(x, 1.)-gaussian_filter(x, 4.) for x in t]; v = d[1]; pk = v == maximum_filter(v, 3); pk[:8] = pk[-8:] = 0; pk[:, :8] = pk[:, -8:] = 0; f = v[pk]; cnt.append([(f > c).sum() for c in CUT]); col.append(np.stack([f, d[0][pk]], 1))
        w = d[0]; q = w == maximum_filter(w, 3); q[:8] = q[-8:] = 0; q[:, :8] = q[:, -8:] = 0; pw.append([(w[q] > c*.45).sum() for c in CUT])
    return np.array(cnt, float), np.array(pw, float), np.concatenate(col)
CUT = (30, 50, 80, 120, 200, 350, 700, 1500)
if __name__ == "__main__":
    A = {"real": meas(real()), "old": meas(sim(O)), "new": meas(sim(W))}; a = A["real"]
    print("cuts (network units)", CUT)
    for i, b in ((0, "F555W"), (1, "F435W")):
        print(b, "real peaks per 256 px tile", a[i].mean(0).round(1))
        for k in ("old", "new"):
            s = A[k][i]; r = a[i].mean(0)/s.mean(0); e = r*np.hypot(a[i].std(0)/a[i].mean(0)/8, s.std(0)/s.mean(0)/len(s)**.5); print(f"   real / {k}: "+"  ".join(f"{x:.2f}+-{y:.2f}" for x, y in zip(r, e)))
    print("colour of F555W peaks: F435W/F555W light ratio, percentiles 10 50 90")
    for lo, hi in ((80, 120), (120, 200), (200, 350), (350, 700), (700, 1500)):
        print(f"   F555W {lo}-{hi}: "+"   ".join(f"{k} "+" ".join(f"{x:.2f}" for x in np.percentile((lambda c: c[:, 1]/c[:, 0])(A[k][2][(A[k][2][:, 0] >= lo) & (A[k][2][:, 0] < hi)]), (10, 50, 90))) for k in A))
