import sys; sys.dont_write_bytecode=True; sys.path[:0]=["/home/alex/noir_ml/mycode/overnight/sim","/home/alex/noir_ml/mycode"]
from simlib import *; import torch, ab_net as M; torch.set_num_threads(1); s=int(sys.argv[1]); arm=sys.argv[2]
c=torch.load(CACHE/f"ab_{arm}.pt",weights_only=False); n=M.Net(); n.load_state_dict(c["e"]); n.eval(); SD=M.S0.SIGMA_DET
raw={b:rd(D/f"m32_ast/ast{s}_{b}.fits" if s else FILES[b][0]) for b in BANDS}
with torch.no_grad():
    x=M.filters(torch.tensor(np.stack([A[b]*(raw[b]-MED[b])+TGT[b] for b in BANDS]),dtype=torch.float32)[None]); H=x.shape[-2]; o=[]
    for i in range(0,H,256): a,e=max(0,i-24),min(H,i+280); o.append(M.flux(n(x[:,:,a:e]))[0,:,i-a:i-a+256])
o=torch.cat(o,1).numpy(); np.save(f"/tmp/claude-1000/s/196184181618/scratchpad/agent_sky2/sm_{arm}_{s}.npy",np.stack([o[b]*float(SD[b])/M.S0.SCALE[b] for b in (0,1)]).astype(np.float32))
