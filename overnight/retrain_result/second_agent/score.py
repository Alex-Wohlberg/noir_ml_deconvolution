"""Independent scorer. new / present / rival on planted frames 101-108."""
import sys, json, pickle; sys.path.insert(0,"/home/alex/noir_ml/mycode")
import os; os.chdir("/home/alex/noir_ml/mycode")
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from scipy.ndimage import maximum_filter, uniform_filter, gaussian_filter
from scipy.spatial import cKDTree
from ast_score import noise, D, R
from benchmark_eval import sky_stats
B=("f555w","f435w"); S=list(range(101,109)); W=Path(__file__).parent
META={b:json.loads((D/f"m32_fullj_sc_{b}/meta.json").read_text()) for b in B}
def image(m,s,b,runs):
    a=META[b]["normalization"]["scale_a"]
    if m=="rival":
        f=np.load(f"overnight/planted/rl_ast{s}_{b}.npy" if s else f"rl_out/rl_{b}.npy").astype(float); return np.stack([f[i:i+128,j:j+128] for i,j in META[b]["corners"]])
    p={"new":"cmd_sky2_cross","old":"cmd_xb_cross"}[m]
    return np.mean([np.load(R/f"{p}{f'_ast{s}' if s else ''}_s{r}"/b/"val_recon.npy").astype(float) for r in runs],0).reshape(-1,128,128)/a
def cat(job):
    m,s,runs,sm,sig=job; out={}; C=np.array(META["f555w"]["corners"]); e=np.zeros((128,128),bool); e[4:-4,4:-4]=True
    for b in B:
        im=image(m,s,b,runs); im=im-np.array([sky_stats(t)[0] for t in im])[:,None,None]
        g=gaussian_filter(im,(0,sm,sm)) if sm else im
        if b=="f555w":
            k,y,x=np.nonzero((g>=maximum_filter(g,(0,3,3)))&(g>0)&e)
            q=lambda l,c,r:np.clip(.5*(l-r)/np.where(l-2*c+r==0,1,l-2*c+r),-.5,.5)
            dy=q(g[k,y-1,x],g[k,y,x],g[k,y+1,x]); dx=q(g[k,y,x-1],g[k,y,x],g[k,y,x+1]); out["p"]=np.c_[C[k,1]+x+dx,C[k,0]+y+dy]
        f=(9*uniform_filter(g,(0,3,3)))[k,y,x]; out[b]=f; out["s"+b]=f/sig[b][k]; P=META[b]["photometry"]
        out["m"+b]=-2.5*np.log10(np.clip(f,1e-9,None)/P["exptime"])+P["stmag_zp"]
    return out
def run(cfg):
    name,arms,sm,rad=cfg; sig=noise()
    with ProcessPoolExecutor(2) as ex:
        jobs=[(a,s) for a in arms for s in [0]+S]; cats=dict(zip(jobs,ex.map(cat,[(arms[a][0],s,arms[a][1],sm,sig) for a,s in jobs])))
    T={s:dict(np.load(D/f"m32_ast/ast{s}_stars.npz")) for s in S}
    v=np.concatenate([T[s]["v"] for s in S]); bv=np.concatenate([T[s]["b"]-T[s]["v"] for s in S]); X=np.concatenate([np.c_[T[s]["x"],T[s]["y"]] for s in S]); fr=np.concatenate([np.full(len(T[s]["v"]),s) for s in S])
    cell=(X[:,1]//256).astype(int)*8+(X[:,0]//256).astype(int); res={}
    for a in arms:
        dz=[]
        for s in S:
            c=cats[a,s]; t=T[s]; g=t["v"]<22; k=np.flatnonzero(c["sf555w"]>10); d,j=cKDTree(c["p"][k]).query(np.c_[t["x"],t["y"]][g]); h=d<=1; dz.append((c["mf555w"][k][j]-t["v"][g])[h])
        zp=np.median(np.concatenate(dz)); res[a]={"zp":zp}
        for mode in ("V","both"):
            rk=(lambda c:c["sf555w"]) if mode=="V" else (lambda c:np.minimum(c["sf555w"],c["sf435w"]))
            for n in ((30471,48585) if mode=="V" else (17527,26542)):
                th=np.sort(rk(cats[a,0]))[-n]
                def found(c,t):
                    k=np.flatnonzero(rk(c)>=th); xy=np.c_[t["x"],t["y"]]; L=cKDTree(c["p"][k]).query_ball_point(xy,rad); o=np.full(len(xy),np.nan)
                    for i,l in enumerate(L):
                        if l:
                            r=c["mf555w"][k[l]]-zp-t["v"][i]; r=r[np.argmin(np.hypot(*(c["p"][k[l]]-xy[i]).T))]
                            if abs(r)<1: o[i]=r
                    return o
                H=np.concatenate([found(cats[a,s],T[s]) for s in S]); F=np.concatenate([found(cats[a,0],T[s]) for s in S])
                res[a][mode,n]=(np.isfinite(H),np.isfinite(F),H,th,np.mean([(rk(cats[a,s])>=th).sum()-n for s in S]))
    pickle.dump((res,v,bv,X,fr,cell),open(W/f"{name}.pkl","wb")); report(name,res,v,bv,fr,cell)
def comp(h,f): return 100*(h.mean()-f.mean())/(1-f.mean())
def jk(fun,sel,cell):
    u=np.unique(cell[sel]); x=np.array([fun(sel&(cell!=c)) for c in u]); return np.sqrt((len(u)-1)/len(u)*((x-x.mean(0))**2).sum(0))
def report(name,res,v,bv,fr,cell):
    A=[a for a in res]; print(f"##### {name}  zp "+", ".join(f"{a} {res[a]['zp']:+.3f}" for a in A))
    for key in [k for k in res[A[0]] if k!="zp"]:
        print("==",key,"thresh/added sources "+", ".join(f"{a} {res[a][key][3]:.2f}/{res[a][key][4]:.0f}" for a in A)); prs=[(A[0],A[1])]+([(A[0],A[2]),(A[1],A[2])] if len(A)>2 else [])
        sels=[("22.5-24",(v>=22.5)&(v<24))]+[(f"{l:.1f}-{l+.5:.1f}",(v>=l)&(v<l+.5)) for l in np.arange(21,24.5,.5)]
        if key[0]=="V": sels+=[("22.5-24 blue<.3",(v>=22.5)&(v<24)&(bv<.3)),("22.5-24 red>.3",(v>=22.5)&(v<24)&(bv>=.3))]
        for lab,s in sels:
            C=lambda a,q:comp(res[a][key][0][q],res[a][key][1][q])
            print(f"{lab:16s} n{s.sum():5d} "+" ".join(f"{a} {C(a,s):5.1f}" for a in A)+" | "+"  ".join(f"{a}-{b} {C(a,s)-C(b,s):+.1f}+-{jk(lambda q:C(a,q)-C(b,q),s,cell):.1f}" for a,b in prs)+" | bias "+" ".join(f"{np.nanmedian(res[a][key][2][s]):+.3f}" for a in A))
        s=sels[0][1]; C=lambda a,q:comp(res[a][key][0][q],res[a][key][1][q]); print("per frame new-old:"," ".join(f"{C(A[0],s&(fr==f))-C(A[1],s&(fr==f)):+.1f}" for f in S),flush=True)
if __name__=="__main__":
    r2=(10,11); main={"new":("new",r2),"old":("old",r2),"rival":("rival",())}
    cfg={"main":("main",main,.7,1.5),"plain1px":("plain1px",main,0,1.0),"null":("null",{"old10":("old",(10,)),"old11":("old",(11,)),"new10":("new",(10,))},.7,1.5)}
    run(cfg[sys.argv[1]])
