from h1 import *
ti={tuple(c):i for i,c in enumerate(CO)}; T={s:dict(np.load(D/f"m32_ast/ast{s}_stars.npz")) for s in S}; OUTT={}
for a in ("all4","sm","rival"):
    bx={}
    for s in [0]+S:
        bx[s]=9*uniform_filter(gaussian_filter(desk(img(a,s,"f435w")),(0,.7,.7)),(0,3,3))
        if s:
            t=T[s]; i=np.rint(np.c_[t["y"],t["x"]]).astype(int); k=np.array([ti[tuple(q//128*128)] for q in i]); y,x=(i%128).T; OUTT.setdefault(a,[]).append(bx[s][k,y,x]-bx[0][k,y,x])
v=np.concatenate([T[s]["v"] for s in S]); fb=np.concatenate([T[s]["fb"] for s in S]); fv=np.concatenate([T[s]["fv"] for s in S])
def rob(X,y):
    w=np.ones(len(y))
    for _ in range(30): b=np.linalg.lstsq(X*w[:,None]**.5,y*w**.5,rcond=None)[0]; r=y-X@b; sg=1.48*np.median(abs(r)); w=1/np.maximum(1,abs(r)/(1.5*sg))
    return b
for lo in (22,22.5,23,23.5):
    q=np.flatnonzero((v>=lo)&(v<lo+.5)); L=f"{lo} n{len(q)}"
    for a in OUTT:
        y=np.concatenate(OUTT[a])[q]; X=np.c_[fb[q],fv[q]*np.median(fb[q])/np.median(fv[q])]; f=lambda i:(lambda b:b[1]/b.sum())(rob(X[i],y[i])); rg=np.random.default_rng(0); L+=f" | {a} guessed share {f(np.arange(len(q))):+.2f}+-{np.std([f(rg.integers(0,len(q),len(q))) for _ in range(60)]):.2f}"
    print(L,flush=True)
