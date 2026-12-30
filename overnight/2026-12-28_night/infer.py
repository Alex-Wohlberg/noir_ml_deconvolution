"""infer.py FRAME NET    image of a small one-pass network, as overnight/hybrid/small.py (checked: same numbers for new_1). NET = new_1 | new_2 | base_2 | wide_1 | ..."""
import sys; sys.dont_write_bytecode = True; sys.path[:0] = ["/home/alex/noir_ml/mycode/overnight/sim", "/home/alex/noir_ml/mycode"]
from simlib import *; import torch, ab_net as M; torch.set_num_threads(1); s, net = int(sys.argv[1]), sys.argv[2]; H0 = Path("/home/alex/noir_ml/mycode/overnight/2026-12-28_night"); dst = H0/f"small/sm_{net}_{s}.npy"
if dst.exists(): sys.exit()
c = torch.load(CACHE/f"ab_{net}.pt" if net.startswith("new") else H0/f"nets/{net}.pt", weights_only=False); n = M.Net(48 if net.startswith("wide") else 24); n.load_state_dict(c["e"]); n.eval(); SD = M.S0.SIGMA_DET
src = lambda b: FILES[b][0] if s == 0 else (H0/"frames" if s > 110 else D/"m32_ast")/f"ast{s}_{b}.fits"; raw = {b: rd(src(b)) for b in BANDS}
with torch.no_grad():
    x = M.filters(torch.tensor(np.stack([A[b]*(raw[b]-MED[b])+TGT[b] for b in BANDS]), dtype=torch.float32)[None]); H = x.shape[-2]; o = []
    for i in range(0, H, 256): a, e = max(0, i-24), min(H, i+280); o.append(M.flux(n(x[:, :, a:e]))[0, :, i-a:i-a+256])
o = torch.cat(o, 1).numpy(); t = dst.with_suffix(".tmp.npy"); np.save(t, np.stack([o[b]*float(SD[b])/M.S0.SCALE[b] for b in (0, 1)]).astype(np.float32)); t.replace(dst)
