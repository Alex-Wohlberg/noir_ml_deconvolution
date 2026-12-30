"""clean REAL frame: independent joint PSF fit to the observed image; are hyb-only sources as real as solver-only ones?"""
import sys; sys.dont_write_bytecode=True
from h1 import *; import ast_make as K; from rl_rival import rd,FILES
c=pickle.load(open(W/"hc_0.pkl","rb")); L={}
for a in ("hyb","all4","rival"):
    for n in (30471,48585): r=c[a]["rf555w"]; L[a,n]=np.flatnonzero(r>=np.sort(r)[-n])
P={a:c[a]["p"] for a in ("hyb","all4","rival")}
far=lambda p,q,r=1.5:cKDTree(q).query(p)[0]>r
h7,a7,h5,a5=[P[a][L[a,n]] for a,n in (("hyb",30471),("all4",30471),("hyb",48585),("all4",48585))]
g={"shared":h7[~far(h7,a7)],"hyb only":h7[far(h7,a7)],"solver only":a7[far(a7,h7)]}; rng=np.random.default_rng(5); listed=np.r_[h5,a5]
def rnd(p):
    o=[]
    for q in p:
        for _ in range(30):
            t,r=rng.uniform(0,2*np.pi),rng.uniform(3,9); z=q+r*np.array([np.cos(t),np.sin(t)])
            if (z>6).all() and (z<2041).all(): o.append(z); break
    o=np.array(o); return o[far(o,listed,2.0)]
g["random near hyb only"]=rnd(g["hyb only"]); base=np.concatenate(list(g.values())); lab=np.concatenate([np.full(len(v),i) for i,v in enumerate(g.values())])
ex=h5[far(h5,base)]; base=np.r_[base,ex]; lab=np.r_[lab,np.full(len(ex),9)]; ex=a5[far(a5,base)]; base=np.r_[base,ex]; lab=np.r_[lab,np.full(len(ex),9)]
print({k:len(v) for k,v in g.items()},"extra 5 sigma",(lab==9).sum()); fit={}; r0=16
for b in B:
    p,cy,cx=K.stamp(b); p=p[cy-24:cy+25,cx-24:cx+25]; F=np.fft.fft2(p); u,v=np.fft.fftfreq(49)[:,None],np.fft.fftfreq(49)[None]; obs=rd(FILES[b][0]).astype(np.float32); out=np.zeros(len(base)); m=14; T=cKDTree(base)
    for i in range(0,2048,128):
        for j in range(0,2048,128):
            i0,i1,j0,j1=max(0,i-m),min(2048,i+128+m),max(0,j-m),min(2048,j+128+m); k=np.flatnonzero((base[:,0]>=j0)&(base[:,0]<j1)&(base[:,1]>=i0)&(base[:,1]<i1)); A=np.zeros((len(k)+1,i1-i0+96,j1-j0+96),np.float32); A[-1]=1
            for n_,q in enumerate(k):
                x,y=base[q]; iy,ix=int(round(y)),int(round(x)); s=np.fft.ifft2(F*np.exp(-2j*np.pi*(u*(y-iy)+v*(x-ix)))).real; A[n_,48+iy-i0-r0:48+iy-i0+r0+1,48+ix-j0-r0:48+ix-j0+r0+1]=s[24-r0:24+r0+1,24-r0:24+r0+1]
            A=A[:,48:-48,48:-48].reshape(len(k)+1,-1); N=(A@A.T).astype(float); f=np.linalg.solve(N+1e-6*np.eye(len(N))*np.trace(N[:-1,:-1])/len(k),(A@obs[i0:i1,j0:j1].ravel()).astype(float)); o=(base[k,0]>=j)&(base[k,0]<j+128)&(base[k,1]>=i)&(base[k,1]<i+128); out[k[o]]=f[:-1][o]
    fit[b]=out; print(b,"done",flush=True)
np.savez(W/"r1.npz",base=base,lab=lab,**fit); cell=(base[:,1]//256).astype(int)*8+(base[:,0]//256).astype(int); SG={"f435w":421/.745,"f555w":881/.9224}
mc=[pickle for _ in ()]
for i,k in enumerate(g):
    q=lab==i; d=np.sort(cKDTree(listed).query(base[q],k=3)[0],1); nb=[(x>1.6).argmax() for x in d]; nn=np.array([x[y] for x,y in zip(d,nb)])
    print(f"{k:22s} n{q.sum()} | "+" | ".join(f"{b}: median {np.median(fit[b][q]/SG[b]):.2f} mean {np.mean(np.clip(fit[b][q]/SG[b],-30,60)):.2f} frac<=1 {np.mean(fit[b][q]/SG[b]<=1):.3f}" for b in B)+f" | median nearest other {np.median(nn):.1f}px")
    if i in(1,2): print("     neighbour <3px:",*[f"{b} median {np.median(fit[b][q][nn<3]/SG[b]):.2f}, frac<=1 {np.mean(fit[b][q][nn<3]/SG[b]<=1):.3f};" for b in B],f"n{(nn<3).sum()}  >=3px:",*[f"{b} median {np.median(fit[b][q][nn>=3]/SG[b]):.2f}, frac<=1 {np.mean(fit[b][q][nn>=3]/SG[b]<=1):.3f};" for b in B])
