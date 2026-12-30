"""score PSF variants and the F435W-absent variant. usage p2.py"""
from h1 import *
import sys; FR=[1,2]; PM=Path("/home/alex/noir_ml/mycode/overnight/hybrid/small"); sig=noise(); T={s:dict(np.load(D/f"m32_ast/ast{s}_stars.npz")) for s in FR}
def sm(s): return np.mean([np.load(PM/f"sm_new_{r}_{s}.npy").astype(float) for r in (1,2)],0)
def im(arm,s,var,b):
    i=("f435w","f555w").index(b)
    if arm=="sm": return til((sm(s) if var=="base" else np.load(W/f"p_sm_{s}_{var}.npy"))[i])
    f=f"rl_out/ast{s}_{b}.npy" if s else f"rl_out/rl_{b}.npy"
    if var!="base" and (W/f"p_rl_{s}_{var}_{b}.npy").exists(): f=W/f"p_rl_{s}_{var}_{b}.npy"
    return til(np.load(f))
clean={a:cats_from({b:im(a,0,"base",b) for b in B},sig) for a in ("sm","rival")}
v=np.concatenate([T[s]["v"] for s in FR]); xx=np.concatenate([np.c_[T[s]["x"],T[s]["y"]] for s in FR]); bv=np.concatenate([T[s]["b"] for s in FR])-v; cell=(xx[:,1]//256).astype(int)*8+(xx[:,0]//256).astype(int); P=(v>=22.5)&(v<24); RES={}
CC={}
def gc(a,s,var):
    if (a,s,var) not in CC: CC[a,s,var]=cats_from({b:im(a,s,var,b) for b in B},sig)
    return CC[a,s,var]
def go(a,var,bs,n,rad=1.5):
    ca={s:gc(a,s,var) for s in FR}; rk=lambda c:np.min([c["r"+b] for b in bs],0); th=np.sort(rk(clean[a]))[-n]; dz=[]
    for s in FR:
        c,t=ca[s],T[s]; g=t["v"]<22; k=np.flatnonzero(c["rf555w"]>10); d,j=cKDTree(c["p"][k]).query(np.c_[t["x"],t["y"]][g]); dz.append((c["mf555w"][k][j]-t["v"][g])[d<=1])
    z=np.median(np.concatenate(dz))
    def f(c,t): k=np.flatnonzero(rk(c)>=th); d,j=cKDTree(c["p"][k]).query(np.c_[t["x"],t["y"]]); return (d<=rad)&(abs(c["mf555w"][k][j]-z-t["v"])<1)
    return np.concatenate([f(ca[s],T[s]) for s in FR]),np.concatenate([f(clean[a],T[s]) for s in FR]),z
C=lambda o,q:comp(o[0][q],o[1][q])
if __name__=="__main__":
    if (W/"p_rl_2_w0.97_f555w.npy").exists() and "noB" not in sys.argv:
        for nm,bs,n in (("V7",("f555w",),30471),("V5",("f555w",),48585),("B7",B,17527),("B5",B,26542)):
            o={(a,w):go(a,w,bs,n) for a in ("sm","rival") for w in ("w0.97","base","w1.03")}; ld=lambda w:(lambda q:C(o["sm",w],q)-C(o["rival",w],q))
            print(nm," ".join(f"{w}: small {C(o['sm',w],P):.1f} rival {C(o['rival',w],P):.1f} lead {ld(w)(P):+.1f}+-{jk(ld(w),P,cell):.1f};" for w in ("w0.97","base","w1.03")),*[f"change of lead {w} {ld(w)(P)-ld('base')(P):+.1f}+-{jk(lambda q:ld(w)(q)-ld('base')(q),P,cell):.1f}" for w in ("w0.97","w1.03")],flush=True)
    if "noB" not in sys.argv: sys.exit()
    s=1; t=T[1]; xy=np.c_[t["x"],t["y"]]; col=t["b"]-t["v"]
    for a in ("sm","rival"):
        g={k:gaussian_filter(desk(im(a,*q,"f435w")),(0,.7,.7)) for k,q in (("full",(1,"base")),("abs",(1,"noB")),("clean",(0,"base")))}; bx={k:9*uniform_filter(x,(0,3,3)) for k,x in g.items()}; ti={tuple(c):i for i,c in enumerate(CO)}
        i=np.rint(xy[:,::-1]).astype(int); k=np.array([ti[tuple(q//128*128)] for q in i]); y,x=(i%128).T; F={q:bx[q][k,y,x] for q in bx}
        for lo in (21.5,22.5,23,23.5):
            q=(t["v"]>=lo)&(t["v"]<lo+(1 if lo==21.5 else .5)); inn=F["abs"][q]-F["clean"][q]; ful=F["full"][q]-F["clean"][q]; r=np.random.default_rng(0); sh_=[np.median(inn[j])/np.median(ful[j]) for j in r.integers(0,q.sum(),(300,q.sum()))]; print(f"{a} {lo} n{q.sum()}: F435W light reported with NO F435W star / with it = {np.median(inn)/np.median(ful):.2f}+-{np.std(sh_):.2f}")
        for n in (17527,26542):
            cf,cn,c0=[cats_from({b:im(a,*q,b) for b in B},sig) for q in ((1,"base"),(1,"noB"),(0,"base"))]; rk=lambda c:np.minimum(c["rf555w"],c["rf435w"]); th=np.sort(rk(c0))[-n]; q=(t["v"]>=22.5)&(t["v"]<24)
            u=lambda c:(cKDTree(c["p"][rk(c)>=th]).query(xy[q])[0]<=1.5).mean(); print(f"   both-filter list {n}: source listed at 22.5-24 positions: star in both {100*u(cf):.1f}%, star absent in F435W {100*u(cn):.1f}%, clean frame {100*u(c0):.1f}%",flush=True)
