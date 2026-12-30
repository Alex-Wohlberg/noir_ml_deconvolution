# bright-star light loss, per run and per frame: same real stars, 9 frames x 2 seeds
import sys; sys.path.insert(0,"/home/alex/noir_ml/mycode/overnight/retrain")
import score_retrain as S, numpy as np
from scipy.ndimage import uniform_filter
from scipy.spatial import cKDTree
c0=S.catalogue("rival",0); m=c0["v"]+.115<19; P=c0["p"][m]; f0=c0["v"][m]
print(m.sum(),"rival stars <19")
def lost(arm,s,zp):
    c=S.catalogue(arm,s); d,j=cKDTree(c["p"]).query(P,k=3,distance_upper_bound=2)
    mg=np.where(np.isfinite(d),np.r_[c["v"],np.inf][j],np.inf).min(1); return mg-zp-(f0+.115)
tot={}
for n,base,z in(("new","cmd_sky2_cross",-.035),("old","cmd_xb_cross",-.034)):
    A=np.array([[lost((base,(r,)),s,z) for r in("_s10","_s11")] for s in(0,101,103,105,107)])
    print(n,"stars >0.3 mag low, rows=frames 0,101,103,105,107, cols=run 10,11:",(A>.3).sum(2).tolist(),"distinct stars ever hit",(A>.3).any((0,1)).sum(),"median offset %.3f"%np.median(A))
    tot[n]=(A>.3).mean((0,1))
d=tot["new"]-tot["old"]; print("per-star failure rate new %.3f old %.3f diff %.3f +- %.3f"%(tot["new"].mean(),tot["old"].mean(),d.mean(),d.std(ddof=1)/len(d)**.5))
