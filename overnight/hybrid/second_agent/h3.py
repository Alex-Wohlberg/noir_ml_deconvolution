import sys; from h1 import *
cats={s:pickle.load(open(W/f"hc_{s}.pkl","rb")) for s in [0]+S}; T={s:dict(np.load(D/f"m32_ast/ast{s}_stars.npz")) for s in S}
al=lambda k:np.concatenate([T[s][k] for s in S]); v=al("v"); bv=al("b")-v; fr=np.repeat(S,[len(T[s]["v"]) for s in S]); cell=(al("y")//256).astype(int)*8+(al("x")//256).astype(int); P=(v>=22.5)&(v<24)
LST=[("V7",("f555w",),30471),("V5",("f555w",),48585),("B7",("f555w","f435w"),17527),("B5",("f555w","f435w"),26542)]
def rank(c,bs): return np.min([c["r"+b] for b in bs],0)
def thin(c,rk,rad):
    """keep only the highest ranked source within rad"""
    keep=np.ones(len(rk),bool)
    for a,b in cKDTree(c["p"]).query_pairs(rad): keep[a if rk[a]<rk[b] else b]=False
    return np.where(keep,rk,-1)
def zps(a):
    dz=[]
    for s in S:
        c,t=cats[s][a],T[s]; k=np.flatnonzero(c["rf555w"]>10); g=(t["v"]<22)&(t["v"]>20); d,j=cKDTree(c["p"][k]).query(np.c_[t["x"],t["y"]][g]); dz.append((c["mf555w"][k][j]-t["v"][g])[d<=1])
    return np.median(np.concatenate(dz))
def run(a,bs,n,rad=1.5,dm=1.,merge=0,zp=None):
    zp=zps(a) if zp is None else zp; rk={s:rank(cats[s][a],bs) for s in [0]+S}
    if merge: rk={s:thin(cats[s][a],rk[s],merge) for s in rk}
    th=np.sort(rk[0])[-n]
    def f(s,t):
        c=cats[s][a]; k=np.flatnonzero(rk[s]>=th); d,j=cKDTree(c["p"][k]).query(np.c_[t["x"],t["y"]]); e=c["mf555w"][k][j]-zp-t["v"]; return (d<=rad)&(abs(e)<dm),e,k[j],d
    h=[f(s,T[s]) for s in S]; g=[f(0,T[s]) for s in S]; near=[cKDTree(cats[s][a]["p"][rk[s]>=th]).query_ball_point(np.c_[T[s]["x"],T[s]["y"]],6,return_length=True)-cKDTree(cats[0][a]["p"][rk[0]>=th]).query_ball_point(np.c_[T[s]["x"],T[s]["y"]],6,return_length=True) for s in S]
    return dict(h=np.concatenate([x[0] for x in h]),f=np.concatenate([x[0] for x in g]),e=np.concatenate([x[1] for x in h]),d=np.concatenate([x[3] for x in h]),d0=np.concatenate([x[3] for x in g]),near=np.concatenate(near),th=th,rk=rk,add=np.mean([(rk[s]>=th).sum()-n for s in S]),n=n)
C=lambda o,q:comp(o["h"][q],o["f"][q])
def diff(o,q,s): return f"{C(o,s)-C(q,s):+.1f}+-{jk(lambda m:C(o,m)-C(q,m),s,cell):.1f}"
if __name__=="__main__":
    A=("hyb","all4","rival","sm","hyb1","hyb2"); Z={a:zps(a) for a in A}; print({a:round(z,3) for a,z in Z.items()})
    for nm,bs,n in LST:
        o={a:run(a,bs,n,zp=Z[a]) for a in A}
        print("\n==",nm,n," ".join(f"{a} {C(o[a],P):.1f}" for a in A),"| hyb-all4",diff(o["hyb"],o["all4"],P),"hyb-rival",diff(o["hyb"],o["rival"],P),"all4-rival",diff(o["all4"],o["rival"],P),"hyb1/2-all4",diff(o["hyb1"],o["all4"],P),diff(o["hyb2"],o["all4"],P),"| near",*[f"{o[a]['near'][P].mean()-o[a]['h'][P].mean():+.3f}" for a in A[:3]])
        print("   added sources per frame",*[f"{a} {o[a]['add']:.0f}" for a in A[:3]])
        for lo in np.arange(21,25,.5):
            s=(v>=lo)&(v<lo+.5)
            if s.sum()<20: continue
            print(f"   {lo} n{s.sum()} hyb-all4 {diff(o['hyb'],o['all4'],s)} hyb-rival {diff(o['hyb'],o['rival'],s)}")
        print("   blue/red hyb-all4",diff(o["hyb"],o["all4"],P&(bv<.3)),diff(o["hyb"],o["all4"],P&(bv>=.3)))
        q={a:run(a,bs,n,zp=Z[a],merge=2.2) for a in A[:3]}; print("   duplicates <2.2px merged: hyb-all4",diff(q["hyb"],q["all4"],P),"hyb-rival",diff(q["hyb"],q["rival"],P))
        q={a:run(a,bs,n,zp=Z[a],rad=1.0) for a in A[:3]}; print("   1 px: hyb-all4",diff(q["hyb"],q["all4"],P),"hyb-rival",diff(q["hyb"],q["rival"],P))
        q={a:run(a,bs,n,zp=Z[a],dm=.5) for a in A[:3]}; print("   0.5 mag: hyb-all4",diff(q["hyb"],q["all4"],P),"hyb-rival",diff(q["hyb"],q["rival"],P))
        iso=P&np.all([o[a]["d0"]>3 for a in A[:3]],0); print(f"   no listed clean source within 3 px (n{iso.sum()}): hyb-all4",diff(o["hyb"],o["all4"],iso),"hyb-rival",diff(o["hyb"],o["rival"],iso)," crowded rest: hyb-all4",diff(o["hyb"],o["all4"],P&~iso),"hyb-rival",diff(o["hyb"],o["rival"],P&~iso))
        if nm=="V7":
            print("   per frame hyb-all4",*[f"{C(o['hyb'],P&(fr==s))-C(o['all4'],P&(fr==s)):+.1f}" for s in S])
            for lo in np.arange(19,24,.5):
                s=(v>=lo)&(v<lo+.5); print(f"   err {lo}",*[f"{a} {np.median(x):+.3f}({1.4826*np.median(abs(x-np.median(x))):.3f})" for a in A[:3] for x in [o[a]['e'][s&o[a]['h']]]])
            for lo,hi in ((21,22),(22,22.5)): s=(v>=lo)&(v<hi); print("   scatter",lo,*[f"{a} {1.4826*np.median(abs(x-np.median(x))):.4f}" for a in A[:2] for x in [o[a]['e'][s&o[a]['h']]]])
            for r in (.7,1,1.5,2,3): print(f"   clean list, sources with a listed neighbour <{r}px:",*[f"{a} {100*2*len(cKDTree(cats[0][a]['p'][o[a]['rk'][0]>=o[a]['th']]).query_pairs(r))/n:.1f}%" for a in A[:3]])
            h=cats[0]["hyb"]; k=o["hyb"]["rk"][0]>=o["hyb"]["th"]; sn=h["snap"][k]; u,c=np.unique(sn[sn>=0],return_counts=True); print("   hyb clean list: snapped %.3f, solver peaks shared by two hyb sources %d"%((sn>=0).mean(),(c>1).sum()))
