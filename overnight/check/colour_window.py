"""Is our colour advantage real or a matter of how light is measured? Same planted stars, same centres for both filters, several measuring windows for BOTH methods.
Window: round Gaussian weight of width s px (or the 3x3 box used until now), sub-pixel centre from the F555W image."""
import sys, numpy as np, ast_score as A, ast_diagnose as G
from scipy.ndimage import maximum_filter, gaussian_filter
from concurrent.futures import ProcessPoolExecutor
from rl_rival import D
W=("box3",.6,.8,1.,1.3,1.7)
def job(a):
    m,s=a; G.BASE,G.RUNS=str(A.R/"cmd_xb_cross"),["","_s10","_s11","_s12"]; I={}
    for b in A.BANDS: I[b],C,_,P=G.tiles("ours" if m=="avg4" else "rival",s,b); I[b,"P"]=P
    k={tuple(c):i for i,c in enumerate(C.tolist())}; t=G.T[s]; v=I["f555w"]; d=gaussian_filter(v,(0,.5,.5)); out=[]
    for x,y,mv,mb in zip(t["x"],t["y"],t["v"],t["b"]):
        r=[np.nan]*(2*len(W))
        if mv<23.5:
            yi,xi=int(round(y)),int(round(x)); i=k[(yi//128*128,xi//128*128)]; yy,xx=yi%128,xi%128
            if 8<=yy<120 and 8<=xx<120:
                q=d[i,yy-2:yy+3,xx-2:xx+3]; a,b=divmod(q[1:4,1:4].argmax(),3); py,px=yy-1+a,xx-1+b                       # strongest pixel within 1 px of the star
                w=np.clip(v[i,py-1:py+2,px-1:px+2],0,None); g=np.arange(-1,2); T=w.sum()+1e-9; cy,cx=py+(w.sum(1)*g).sum()/T,px+(w.sum(0)*g).sum()/T
                Y,X=np.mgrid[py-5:py+6,px-5:px+6]; f=[]
                for z in W:
                    K=((abs(Y-py)<=1)&(abs(X-px)<=1))*1. if z=="box3" else np.exp(-((Y-cy)**2+(X-cx)**2)/2/z**2)
                    f+=[(K*I[b][i,py-5:py+6,px-5:px+6]).sum() for b in ("f435w","f555w")]
                r=f
        out.append(r)
    return m,s,np.array(out),t["v"],t["b"]
if __name__=="__main__":
    with ProcessPoolExecutor(2) as ex: R=list(ex.map(job,[(m,s) for m in ("avg4","rival") for s in G.S]))
    F={m:np.concatenate([r[2] for r in R if r[0]==m]) for m in ("avg4","rival")}; v=np.concatenate([r[3] for r in R if r[0]=="avg4"]); c=np.concatenate([r[4]-r[3] for r in R if r[0]=="avg4"]); E={}
    for m in F:
        for j,z in enumerate(W):
            with np.errstate(all="ignore"): e=-2.5*np.log10(F[m][:,2*j]/F[m][:,2*j+1])-c; vm=-2.5*np.log10(F[m][:,2*j+1])-v
            g=(v<22)&np.isfinite(e)&np.isfinite(vm); e=e-np.median(e[g]); vm=vm-np.median(vm[g]); E[m,z]=(e,vm)
    ok=np.all([np.isfinite(e)&(abs(vm)<1) for e,vm in E.values()],0); rng=np.random.default_rng(0)
    print("colour scatter (mag) of the same planted stars, all four frames; every star measured within 1 mag by every window")
    for lo,hi in ((21,22),(22,22.5),(22.5,23),(23,23.5)):
        q=np.flatnonzero(ok&(v>=lo)&(v<hi)); print(f"F555W {lo}-{hi} n{len(q)}"); 
        for m in F: print(f"   {m:5s} "+"  ".join(f"{z}: {A.mad(E[m,z][0][q]):.3f}" for z in W)+"   | F555W scatter "+"  ".join(f"{z}: {A.mad(E[m,z][1][q]):.3f}" for z in W))
        B=[(min(A.mad(E["avg4",z][0][i]) for z in W)-min(A.mad(E["rival",z][0][i]) for z in W), A.mad(E["avg4","box3"][0][i])-A.mad(E["rival","box3"][0][i])) for i in rng.choice(q,(200,len(q)))]; b=np.array(B); print(f"   ours minus rival: box3 for both {A.mad(E['avg4','box3'][0][q])-A.mad(E['rival','box3'][0][q]):+.3f}+-{b[:,1].std():.3f};  best window for each {min(A.mad(E['avg4',z][0][q]) for z in W)-min(A.mad(E['rival',z][0][q]) for z in W):+.3f}+-{b[:,0].std():.3f}")
