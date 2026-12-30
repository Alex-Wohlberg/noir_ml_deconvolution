import s14, score as Q, numpy as np
from score import *
Q.S[:]=[1,2,3,4]; A4=("x",("","_s10","_s11","_s12")); arms={"small1":("small",("new_1",)),"small2":("small",("new_2",)),"avg4":A4,"rival":("rival",())}
if __name__=="__main__":
    sig=noise(); T={s:dict(np.load(D/f"m32_ast/ast{s}_stars.npz")) for s in Q.S}
    with ProcessPoolExecutor(2) as ex: jobs=[(a,s) for a in arms for s in Q.S]; cats=dict(zip(jobs,ex.map(cat,[(arms[a][0],s,arms[a][1],.7,sig) for a,s in jobs])))
    F={}
    for a in arms:
        o=[]
        for s in Q.S:
            c,t=cats[a,s],T[s]; d,j=cKDTree(c["p"]).query(np.c_[t["x"],t["y"]]); o.append(np.c_[t["v"],t["b"]-t["v"],c["mf555w"][j]-t["v"],c["mf435w"][j]-t["b"],d,c["ff435w"][j] if "ff435w" in c else c["f435w"][j]])
        F[a]=np.concatenate(o)
    ok=np.all([(F[a][:,4]<1.5)&(F[a][:,5]>0) for a in arms],0)
    for lo,hi in ((21,22),(22,22.5),(22.5,23),(23,23.5),(23.5,24)):
        q=ok&(F["avg4"][:,0]>=lo)&(F["avg4"][:,0]<hi)&(F["avg4"][:,1]>-.6)&(F["avg4"][:,1]<1.5)
        for a in arms:
            f=F[a]; z=np.median((f[:,2])[ok&(f[:,0]<22)]); zb=np.median((f[:,3])[ok&(f[:,0]<22)]); bv=f[q,1]; dc=(f[q,3]-zb)-(f[q,2]-z); red=bv>.3
            print(f"{lo}-{hi} n{q.sum()} {a:7s} F555W bias {np.median(f[q,2]-z):+.3f} nMAD {1.4826*np.median(abs(f[q,2]-z-np.median(f[q,2]-z))):.3f} | colour err: blue {np.median(dc[~red]):+.3f} red {np.median(dc[red]):+.3f} nMAD {1.4826*np.median(abs(dc-np.median(dc))):.3f}")
    Q.run(("small1px",{"small1":arms["small1"],"avg4":A4,"rival":arms["rival"]},0,1.0))
