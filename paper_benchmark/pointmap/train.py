"""train.py INPUT SEED    small network: deconvolved image(s) -> probability that a star (F555W < 24.5) is centred in each pixel, its light and its sub-pixel offset.
INPUT: runs4 (mean, scatter, min, max of the four solves + observed) | avg (their mean + observed) | one (first solve + observed) | rival (Lucy-Richardson + observed) | obs (observed only)
Two-fold over tiles: every tile is predicted by a network that never saw it. Writes pm_INPUT_SEED.npy: (32 tiles, 4 maps: p, magnitude, dx, dy)."""
import sys; from pathlib import Path; D = Path(__file__).resolve().parent; sys.path.insert(0, str(D.parent))
from common import *
import torch, torch.nn as nn, torch.nn.functional as Fn, time
from benchmark_eval import sky_stats
torch.set_num_threads(1); w, seed = sys.argv[1], int(sys.argv[2]); torch.manual_seed(seed); rng = np.random.default_rng(seed)
cut = lambda im: np.stack([im[i:i+128, j:j+128] for i, j in TILES]).astype(float); sub = lambda s: np.stack([t-sky_stats(t)[0] for t in s])
runs = [sub(np.load(H/f"cache/ours_sim_{k}.npy").reshape(-1, 128, 128)) for k in (1, 2, 3, 4)]; obs = cut(F["obs"][1]); obs = (obs-np.median(obs))/obs.std()*3
A = lambda x: np.arcsinh(x/881.); a4 = np.stack([A(r) for r in runs])
X = dict(runs4=[A(np.mean(runs, 0)), a4.std(0), a4.min(0), a4.max(0)], avg=[A(np.mean(runs, 0))], one=[a4[0]], rival=[A(sub(cut(np.load(H/"cache/rival.npy"))))], obs=[])[w]
X = torch.tensor(np.stack(X+[np.arcsinh(obs)], 1), dtype=torch.float32)
Y = np.zeros((32, 4, 128, 128)); Y[:, 1] = 99; order = np.argsort(-F["v"])                                    # brightest star written last, so it owns the pixel
IDX = {(i//128, j//128): q for q, (i, j) in enumerate(TILES)}
for x, y, v in zip(F["x"][order], F["y"][order], F["v"][order]):
    r, c = int(np.rint(y)), int(np.rint(x)); q = IDX.get((r//128, c//128))
    if v < 24.5 and q is not None: Y[q, :, r % 128, c % 128] = 1, v, x-c, y-r
Y = torch.tensor(Y, dtype=torch.float32); print(w, "stars in tiles", int(Y[:, 0].sum()))
class Net(nn.Module):
    def __init__(s, c, h=24):
        super().__init__(); s.a = nn.Conv2d(c, h, 3, padding=1); s.b = nn.ModuleList([nn.Conv2d(h, h, 3, padding=1) for _ in range(4)]); s.o = nn.Conv2d(h, 4, 1); nn.init.constant_(s.o.bias, 0); s.o.bias.data[0] = -4.
    def forward(s, x):
        h = Fn.gelu(s.a(x))
        for l in s.b: h = h+Fn.gelu(l(h))
        return s.o(h)
def tf(t, k, vec=False):
    f, r = k // 4, k % 4; t = torch.rot90(t.flip(-1) if f else t, r, (-2, -1))
    if vec:
        t = t.clone(); dx, dy = t[:, 2].clone(), t[:, 3].clone(); dx = -dx if f else dx
        for _ in range(r): dx, dy = dy, -dx
        t[:, 2], t[:, 3] = dx, dy
    return t
out = np.zeros((32, 4, 128, 128)); E = int(sys.argv[3]) if len(sys.argv) > 3 else 700; s0 = time.time(); S = 64
for fold in ((0, 1) if len(sys.argv) < 5 else (int(sys.argv[4]),)):
    tr = [k for k in range(32) if k % 2 != fold]; te = [k for k in range(32) if k % 2 == fold]; net = Net(X.shape[1]); opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=E)
    for ep in range(E):
        if True:
            b = rng.choice(tr, 8); k = int(rng.integers(8)); i, j = rng.integers(4, 125-S-4+1, 2); s_ = (Ellipsis, slice(i, i+S), slice(j, j+S)); x, y = tf(X[b][s_], k), tf(Y[b][s_], k, True); o = net(x)[..., 4:-4, 4:-4]; y = y[..., 4:-4, 4:-4]; g = y[:, 0]
            l = Fn.binary_cross_entropy_with_logits(o[:, 0], g)*20 + ((o[:, 1]+23-y[:, 1]).abs()*g).sum()/g.sum() + (((o[:, 2:]-y[:, 2:])**2).sum(1)*g).sum()/g.sum(); opt.zero_grad(); l.backward(); opt.step(); sch.step()
    with torch.no_grad():
        q = 0
        for k in range(8):                                                                                      # mean over the 8 orientations
            o = net(tf(X[te], k)); o = torch.cat([torch.sigmoid(o[:, :1]), o[:, 1:]], 1); f, r = k // 4, k % 4; dx, dy = o[:, 2].clone(), o[:, 3].clone(); o = torch.rot90(o, -r, (-2, -1)); dx, dy = torch.rot90(dx, -r, (-2, -1)), torch.rot90(dy, -r, (-2, -1))
            for _ in range(r): dx, dy = -dy, dx
            if f: o = o.flip(-1); dx, dy = -dx.flip(-1), dy.flip(-1)
            q = q+torch.stack([o[:, 0], o[:, 1]+23, dx, dy], 1)/8
        out[te] = q.numpy()
    print(w, seed, "fold", fold, "loss", round(l.item(), 3), round(time.time()-s0), "s", flush=True)
np.save(D/f"pm_{w}_{seed}{'_f'+sys.argv[4] if len(sys.argv) > 4 else ''}.npy", out)
