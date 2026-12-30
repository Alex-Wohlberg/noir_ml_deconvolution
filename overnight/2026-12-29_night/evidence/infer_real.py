"""infer_real.py: image of the small network base_2 on frames 1-4, recipe of ../../2026-12-28_night/infer.py, written to work/. Checked on frame 1 with new_1 against hybrid/small."""
import sys; sys.dont_write_bytecode = True; sys.path[:0] = ["/home/alex/noir_ml/mycode/overnight/sim", "/home/alex/noir_ml/mycode"]
from simlib import *; import torch, ab_net as M; torch.set_num_threads(1); N0 = Path("/home/alex/noir_ml/mycode/overnight/2026-12-28_night"); W = Path(__file__).resolve().parent/"work"
def run(s, net):
    assert s in (0, 1, 2, 3, 4); c = torch.load(CACHE/f"ab_{net}.pt" if net.startswith("new") else N0/f"nets/{net}.pt", weights_only=False); n = M.Net(24); n.load_state_dict(c["e"]); n.eval(); SD = M.S0.SIGMA_DET; raw = {b: rd(FILES[b][0] if s == 0 else D/f"m32_ast/ast{s}_{b}.fits") for b in BANDS}
    with torch.no_grad():
        x = M.filters(torch.tensor(np.stack([A[b]*(raw[b]-MED[b])+TGT[b] for b in BANDS]), dtype=torch.float32)[None]); H = x.shape[-2]; o = []
        for i in range(0, H, 256): a, e = max(0, i-24), min(H, i+280); o.append(M.flux(n(x[:, :, a:e]))[0, :, i-a:i-a+256])
    o = torch.cat(o, 1).numpy(); return np.stack([o[b]*float(SD[b])/M.S0.SCALE[b] for b in (0, 1)]).astype(np.float32)
if __name__ == "__main__":
    q = run(1, "new_1"); r = np.load("/home/alex/noir_ml/mycode/overnight/hybrid/small/sm_new_1_1.npy"); print("new_1 frame 1, largest difference to hybrid/small:", abs(q-r).max(), "of", r.max(), flush=True)
    for s in (1, 2, 3, 4): np.save(W/f"sm_base_2_{s}.npy", run(s, "base_2")); print(s, flush=True)
