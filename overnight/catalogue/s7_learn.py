"""Learned ranking. Positives: candidates on planted stars. Reference class: all clean-frame candidates (a MIXTURE of real and
false; no truth exists there). Brightness is matched between the classes before training, and magnitude, colour and position are not
features, so the model can only learn what a point source LOOKS like at a given F555W brightness. Cross-fitted on a checkerboard of
tiles: no tile is ranked by a model that has seen it. Rank = brightness x exp(beta x log-odds)."""
from feats import *
import torch; torch.set_num_threads(1)
import catlib; SIZES["V"] = (18102, 30471, 48585, 70000); SIZES["both"] = (11796, 17527, 26542, 40000)
T = truth(DEV); S0 = (0,)+DEV; CFG = (("V", 1), ("both", 1), ("V", 2), ("both", 2), ("V", 3), ("both", 3))
def X(o, runs):
    q = np.maximum(o["s"+V], 1.); r = lambda k: np.clip(o[k]/q, -3, 5)
    F = [r("w0.8"+V), r("w1.3"+V), r("w1.7"+V), r("a5"+V), np.clip(o["d"+V], -5, 5), o["dbright"], np.log1p(o["crowd"]), np.log(1+np.clip(o["bg"+V], 0, None))]
    if runs: F += [np.log(.1+o["rs"+V]), o["rm"+V]/q, o["nrun"], o["wander"]]
    return np.stack(F, 1).astype(np.float32)
def pos(o, s):   # candidate that recovers each planted star (1.2 px, 1 mag)
    c = cat(o); t = stars(s); return np.unique(find(c, o["s"+V] > 1, t, -.03 if "nrun" in o else -.12, 1.2))[1:]
def train(P, U, wU, seed, hidden):
    torch.manual_seed(seed); net = torch.nn.Sequential(torch.nn.Linear(P.shape[1], hidden), torch.nn.SiLU(), torch.nn.Linear(hidden, 1)) if hidden else torch.nn.Linear(P.shape[1], 1)
    x = torch.tensor(np.r_[P, U]); y = torch.tensor(np.r_[np.ones(len(P)), np.zeros(len(U))]).float(); w = torch.tensor(np.r_[np.ones(len(P))/len(P), wU/wU.sum()]).float(); op = torch.optim.AdamW(net.parameters(), 1e-2, weight_decay=.05)
    for _ in range(400): op.zero_grad(); (torch.nn.functional.binary_cross_entropy_with_logits(net(x)[:, 0], y, reduction="none")*w).sum().backward(); op.step()
    return net
def go(m, runs, hidden, tab, ref):
    fold = lambda o: ((o["t"]//16+o["t"] % 16) % 2).astype(int); x = {s: X(tab[s], runs) for s in S0}; mu, sd = x[0].mean(0), x[0].std(0)+1e-6; x = {s: (v-mu)/sd for s, v in x.items()}; L = {s: np.zeros(len(x[s])) for s in S0}; eb = np.r_[np.arange(1, 12, .5), 15, 25, 1e9]
    for f in (0, 1):
        i = {s: pos(tab[s], s) for s in DEV}; i = {s: a[fold(tab[s])[a] == f] for s, a in i.items()}; P = np.concatenate([x[s][i[s]] for s in DEV]); fp = np.concatenate([tab[s]["s"+V][i[s]] for s in DEV]); u = np.flatnonzero((fold(tab[0]) == f) & (tab[0]["s"+V] > 1)); hp, hu = np.histogram(fp, eb)[0], np.histogram(tab[0]["s"+V][u], eb)[0]; w = (hp/np.maximum(hu, 1))[np.digitize(tab[0]["s"+V][u], eb)-1]
        nets = [train(P, x[0][u], w, q, hidden) for q in range(3 if hidden else 1)]
        for s in S0: g = fold(tab[s]) != f; L[s][g] = np.mean([n(torch.tensor(x[s][g]))[:, 0].detach().numpy() for n in nets], 0)
        if not hidden: print("   weights", np.round(nets[0].weight.detach().numpy()[0], 2))
    for beta in (.05, .1, .2, .4): line(f"{m} {'runs ' if runs else ''}h{hidden} beta={beta}", {s: cat(tab[s], tab[s]["s"+V]*np.exp(beta*np.clip(L[s], -4, 4)), tab[s]["s"+B]*np.exp(beta*np.clip(L[s], -4, 4))) for s in S0}, ref, T, CFG)
for m in ("avg4", "rival"):
    tab = {s: table(m, s) for s in S0}; ref = {"cats": {s: cat(tab[s]) for s in S0}}
    if m == "avg4":
        for k in (.3, 1.): line(f"mean-{k}*scatter", {s: cat(tab[s], tab[s]["s"+V]-k*tab[s]["rs"+V], tab[s]["s"+B]-k*tab[s]["rs"+B]) for s in S0}, ref, T, CFG)
        line("runs 0.15", {s: cat(tab[s], tab[s]["s"+V]*(1-.15*(4-tab[s]["nrun"])), tab[s]["s"+B]*(1-.15*(4-tab[s]["nrun"]))) for s in S0}, ref, T, CFG)
    for runs in ((False, True) if m == "avg4" else (False,)):
        for h in (0, 16): go(m, runs, h, tab, ref)
