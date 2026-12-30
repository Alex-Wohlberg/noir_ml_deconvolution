import numpy as np
from pathlib import Path
R=Path.home()/"noir_ml/results/cmd_fullframe"
l=lambda a,s,b:np.load(R/f"{a}{s}/{b}/val_recon.npy",mmap_mode="r").reshape(-1,128,128)[::4].astype(float)
rms=lambda x:np.sqrt((x**2).mean())
for b in("f435w","f555w"):
  for s in("_ast101","_ast105"):
    n0,n1,o0,o1=[l(a,s+r,b) for a in("cmd_sky2_cross","cmd_xb_cross") for r in("_s10","_s11")]
    print(b,s,f"flux new/old {(n0+n1).sum()/(o0+o1).sum():.4f} | rms new s10-s11 {rms(n0-n1):.4g} old s10-s11 {rms(o0-o1):.4g} new-old s10 {rms(n0-o0):.4g} s11 {rms(n1-o1):.4g} avg new-avg old {rms((n0+n1-o0-o1)/2):.4g}")
