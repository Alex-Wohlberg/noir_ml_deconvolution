"""infer.py: images of the small networks new_1 and base_2 (recipe of 2026-12-28_night/infer.py) for frames 131-134; first a check: frame 1 must equal the stored image."""
import sys; sys.dont_write_bytecode = True; sys.path[:0] = ["/home/alex/noir_ml/mycode/overnight/sim", "/home/alex/noir_ml/mycode"]
from simlib import *; import torch, ab_net as M; torch.set_num_threads(1); H0 = Path("/home/alex/noir_ml/mycode/overnight/2026-12-28_night"); HERE = Path("/home/alex/noir_ml/mycode/overnight/2026-12-29_night/confirm"); SD = M.S0.SIGMA_DET
def run(raw, net):
    c = torch.load(CACHE/f"ab_{net}.pt" if net.startswith("new") else H0/f"nets/{net}.pt", weights_only=False); n = M.Net(24); n.load_state_dict(c["e"]); n.eval()
    with torch.no_grad():
        x = M.filters(torch.tensor(np.stack([A[b]*(raw[b]-MED[b])+TGT[b] for b in BANDS]), dtype=torch.float32)[None]); H = x.shape[-2]; o = []
        for i in range(0, H, 256): a, e = max(0, i-24), min(H, i+280); o.append(M.flux(n(x[:, :, a:e]))[0, :, i-a:i-a+256])
    o = torch.cat(o, 1).numpy(); return np.stack([o[b]*float(SD[b])/M.S0.SCALE[b] for b in (0, 1)]).astype(np.float32)
if __name__ == "__main__":
    r1 = {b: rd(D/f"m32_ast/ast1_{b}.fits") for b in BANDS}
    for net, f in (("new_1", CODE/"overnight/hybrid/small/sm_new_1_1.npy"), ("base_2", HERE.parent/"evidence/work/sm_base_2_1.npy")): q = run(r1, net); print("frame 1", net, "equal to the stored image:", np.array_equal(q, np.load(f)), "largest difference", abs(q-np.load(f)).max(), flush=True)
    for s in (131, 132, 133, 134):
        for net in ("new_1", "base_2"): np.save(HERE/f"small/sm_{net}_{s}.npy", run({b: rd(HERE/f"frames/ast{s}_{b}.fits") for b in BANDS}, net)); print(s, net, flush=True)
