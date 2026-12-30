"""What is a change of validation loss worth? The finished one-pass networks on this folder's validation set, whose completeness differences are known (variable/score.txt)."""
from g2 import *
torch.set_num_threads(1); vs = Source("G", VAL[0], VAL[1], VAL[2]); val = [vs() for _ in range(VAL[3])]; L = {}
def pix(n2, o, t, B, T): z = n2(o, T); return np.array([loss(z[i:i+1], t[i:i+1], o[i:i+1], B.pick(slice(i, i+1)), T.one[i:i+1]).item() for i in range(4)])
def wrap(a): n = Net(a == "G"); n.load_state_dict(torch.load(HERE.parent/f"nets/{a}_1.pt", weights_only=False)["e"]); return lambda o, T: n(*inputs(o, T))
with torch.no_grad():
    size = np.concatenate([torch.sqrt(1/B.ps2[:, 1]).numpy() for o, t, B, T in val]); size /= float((1/Batch([nominal()], 64).ps2[0, 1])**.5)
    for a in ("G", "P", "blind"): f = wrap(a); L[a] = np.concatenate([pix(f, o, t, B, told_batch(a, B, vs.blind)) for o, t, B, T in val])
    for a in sys.argv[1:]: n = Net2(Net(BASE[arm_of(a)] == "G"), **torch.load(NETS/f"{a}_2.pt", weights_only=False)["cfg"]); n.load_state_dict(torch.load(NETS/f"{a}_2.pt", weights_only=False)["e"]); L[a] = np.concatenate([pix(n, o, t, B, told_batch(BASE[arm_of(a)], B, vs.blind)) for o, t, B, T in val])
for lo, hi in ((0, 9), (0, .85), (.85, 1.15), (1.15, 9)):
    k = (size >= lo) & (size < hi); print(f"PSF size {lo}-{hi}, {k.sum()} scenes: G {L['G'][k].mean():.4f}; minus G: "+"  ".join(f"{a} {(v-L['G'])[k].mean():+.4f} +- {(v-L['G'])[k].std()/k.sum()**.5:.4f}" for a, v in L.items() if a != "G"))
