"""train_all.py LIMIT SEED FOLD    star map from the average of four solves + observed image, F555W.
LIMIT  faintest star used as a label (28 = every simulated star, 24.5 = the first version)
FOLD   0 | 1  train on half of the simulated tiles, predict the other half -> all/sim_LIMIT_SEED_fFOLD.npy
       real   train on all simulated tiles, predict the REAL frames: clean and planted 1-4 -> all/real_LIMIT_SEED.npy (5, 256, 4, 128, 128) float16
Weights are saved. Every tile, simulated or real, gets the same treatment: own sky removed, same units."""
import sys, json, time; from pathlib import Path; D = Path(__file__).resolve().parent; sys.path.insert(0, str(D.parent))
from common import *
import torch, torch.nn as nn, torch.nn.functional as Fn
from benchmark_eval import sky_stats
A = lambda x: np.arcsinh(x/881.); sub = lambda s: np.stack([t-sky_stats(t)[0] for t in s]); cut = lambda im: np.stack([im[i:i+128, j:j+128] for i, j in TILES]).astype(float); OB = 3000.
def inputs(avg, obs): return torch.tensor(np.stack([A(sub(avg)), np.arcsinh(sub(obs)/OB)], 1), dtype=torch.float32)
def sim(): return inputs(np.mean([np.load(H/f"cache/ours_sim_{k}.npy").reshape(-1, 128, 128) for k in (1, 2, 3, 4)], 0).astype(float), cut(F["obs"][1]))
def real(s):
    from red_pnp_deconvolve import TorchNorm; from rl_rival import D as DD
    R = Path("/home/alex/noir_ml/results/cmd_fullframe"); a = f"_ast{s}" if s else ""; d = DD/f"m32_fullj_sc{a}_f555w"
    o = TorchNorm(json.loads((d/"norm.json").read_text())["observed"]).inverse(torch.from_numpy(np.load(d/"val_observed.npy")).double()).numpy()[:, 0]
    return inputs(np.mean([np.load(R/f"cmd_xb_cross{a}{r}/f555w/val_recon.npy").reshape(-1, 128, 128) for r in ("", "_s10", "_s11", "_s12")], 0).astype(float), o)
def labels(lim):
    Y = np.zeros((32, 4, 128, 128)); Y[:, 1] = 99; order = np.argsort(-F["v"]); IDX = {(i//128, j//128): q for q, (i, j) in enumerate(TILES)}     # brightest written last
    for x, y, v in zip(F["x"][order], F["y"][order], F["v"][order]):
        r, c = int(np.rint(y)), int(np.rint(x)); q = IDX.get((r//128, c//128))
        if v < lim and q is not None: Y[q, :, r % 128, c % 128] = 1, v, x-c, y-r
    return torch.tensor(Y, dtype=torch.float32)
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
@torch.no_grad()
def predict(net, X):
    q = 0
    for k in range(8):
        o = net(tf(X, k)); o = torch.cat([torch.sigmoid(o[:, :1]), o[:, 1:]], 1); f, r = k // 4, k % 4; dx, dy = o[:, 2].clone(), o[:, 3].clone(); o = torch.rot90(o, -r, (-2, -1)); dx, dy = torch.rot90(dx, -r, (-2, -1)), torch.rot90(dy, -r, (-2, -1))
        for _ in range(r): dx, dy = -dy, dx
        if f: o = o.flip(-1); dx, dy = -dx.flip(-1), dy.flip(-1)
        q = q+torch.stack([o[:, 0], o[:, 1]+23, dx, dy], 1)/8
    return q.numpy()
def fit(X, Y, tr, seed, E=700, S=64):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = Net(X.shape[1]); opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=E)
    for _ in range(E):
        b = rng.choice(tr, 8); k = int(rng.integers(8)); i, j = rng.integers(4, 125-S-4+1, 2); s_ = (Ellipsis, slice(i, i+S), slice(j, j+S)); x, y = tf(X[b][s_], k), tf(Y[b][s_], k, True); o = net(x)[..., 4:-4, 4:-4]; y = y[..., 4:-4, 4:-4]; g = y[:, 0]
        l = Fn.binary_cross_entropy_with_logits(o[:, 0], g)*20 + ((o[:, 1]+23-y[:, 1]).abs()*g).sum()/g.sum() + (((o[:, 2:]-y[:, 2:])**2).sum(1)*g).sum()/g.sum(); opt.zero_grad(); l.backward(); opt.step(); sch.step()
    return net, l.item()
if __name__ == "__main__":
    torch.set_num_threads(1); lim, seed, fold = float(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; X, Y = sim(), labels(lim); s0 = time.time()
    tr = list(range(32)) if fold == "real" else [k for k in range(32) if k % 2 != int(fold)]; net, l = fit(X, Y, tr, seed); torch.save(net.state_dict(), D/f"all/net_{sys.argv[1]}_{seed}_{fold}.pt")
    if fold == "real": np.save(D/f"all/real_{sys.argv[1]}_{seed}.npy", np.stack([np.concatenate([predict(net, x) for x in real(s).split(32)]) for s in (0, 1, 2, 3, 4)]).astype(np.float32))
    else: te = [k for k in range(32) if k % 2 == int(fold)]; np.save(D/f"all/sim_{sys.argv[1]}_{seed}_f{fold}.npy", predict(net, X[te]))
    print(*sys.argv[1:], "stars", int(Y[:, 0].sum()), "loss", round(l, 3), round(time.time()-s0), "s", flush=True)
