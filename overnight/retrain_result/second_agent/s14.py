import score as Q, numpy as np
from pathlib import Path
Q.S[:]=[1,2,3,4]; W=Path("/tmp/claude-1000/s/196184181618/scratchpad/agent_sky2"); base=Q.image
def image(m,s,b,runs):
    C=Q.META[b]["corners"]; t=lambda f:np.stack([f[i:i+128,j:j+128] for i,j in C]).astype(float)
    if m=="rival": return t(np.load(f"rl_out/ast{s}_{b}.npy" if s else f"rl_out/rl_{b}.npy"))
    if m=="small": return t(np.mean([np.load(W/f"sm_{r}_{s}.npy")[("f435w","f555w").index(b)] for r in runs],0))
    a=Q.META[b]["normalization"]["scale_a"]; return np.mean([np.load(Q.R/f"cmd_xb_cross{f'_ast{s}' if s else ''}{r}"/b/"val_recon.npy").astype(float) for r in runs],0).reshape(-1,128,128)/a
Q.image=image
if __name__=="__main__":
    A4=("x",("","_s10","_s11","_s12")); riv=("rival",())
    for nm,a in (("small1_vs_avg4",{"small_new1":("small",("new_1",)),"crossavg4":A4,"rival":riv}),("small2_vs_avg4",{"small_new2":("small",("new_2",)),"crossavg4":A4,"rival":riv}),("smallOLD_vs_avg4",{"small_old1":("small",("old_1",)),"crossavg4":A4,"rival":riv})): Q.run((nm,a,.7,1.5))
