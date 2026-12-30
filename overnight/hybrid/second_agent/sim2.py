"""simulated field with full truth: real/false counts of hyb, solver, rival (F555W list)"""
import sys; sys.dont_write_bytecode=True; sys.path[:0]=["/home/alex/noir_ml/mycode/overnight/sim","/home/alex/noir_ml/mycode"]
import numpy as np, torch, os; from pathlib import Path; from scipy.ndimage import maximum_filter,uniform_filter,gaussian_filter; from scipy.spatial import cKDTree
import ab_net as M; from benchmark_eval import sky_stats; C=Path("/home/alex/noir_ml/mycode/paper_benchmark/cache"); CA=Path("/home/alex/noir_ml/mycode/overnight/sim/cache"); torch.set_num_threads(1); F=dict(np.load(C/"field.npz")); P=1024
TL=[(i,j) for a,i in enumerate(range(0,P,128)) for c,j in enumerate(range(0,P,128)) if (a+c)%2==0]
def ins(x,y,e=4): i,j=np.round(y).astype(int),np.round(x).astype(int); ok=(i>=0)&(i<P)&(j>=0)&(j<P)&((i//128+j//128)%2==0); return ok&(i%128>=e)&(i%128<128-e)&(j%128>=e)&(j%128<128-e)
sm=0
with torch.no_grad():
    for r in (1,2): c=torch.load(CA/f"ab_new_{r}.pt",weights_only=False); n=M.Net(); n.load_state_dict(c["e"]); n.eval(); sm=sm+.5*M.flux(n(M.filters(torch.tensor(F["obs"],dtype=torch.float32)[None])))[0].numpy()*np.array(M.S0.SIGMA_DET)[:,None,None]
sol=np.zeros((P,P)); q=np.mean([np.load(C/f"ours_sim_{k}.npy") for k in (1,2,3,4)],0).reshape(-1,128,128)
for t,(i,j) in zip(q,TL): sol[i:i+128,j:j+128]=t
riv=np.load(C/"rival.npy"); print("shapes",sm.shape,riv.shape,"flux sums small/sol/rival/truth on tiles",[round(float(sum(z[i:i+128,j:j+128].sum() for i,j in TL)/1e6),2) for z in (sm[1],sol,riv,F["ideal"][1])])
def cat(im):
    o=[]
    for i,j in TL:
        t=im[i:i+128,j:j+128].astype(float); t=t-sky_stats(t)[0]; g=gaussian_filter(t,.7); k=(g>=maximum_filter(g,3))&(g>0); k[:4]=k[-4:]=False; k[:,:4]=k[:,-4:]=False; y,x=np.nonzero(k); h=lambda l,c,r:np.clip(.5*(l-r)/np.where(l-2*c+r==0,1,l-2*c+r),-.5,.5)
        o.append(np.c_[j+x+h(g[y,x-1],g[y,x],g[y,x+1]),i+y+h(g[y-1,x],g[y,x],g[y+1,x]),(9*uniform_filter(g,3))[y,x]])
    return np.concatenate(o)
c={"solver":cat(sol),"rival":cat(riv),"small":cat(sm[1])}; h=c["small"].copy(); d,j=cKDTree(c["solver"][:,:2]).query(h[:,:2]); p=np.where((d<=1)[:,None],c["solver"][j,:2],h[:,:2]); D=np.zeros((P,P))
for i,jj in TL: t=sol[i:i+128,jj:jj+128]; D[i:i+128,jj:jj+128]=9*uniform_filter(t-sky_stats(t)[0],3)
ix=np.rint(p).astype(int).clip(0,P-1); hyb=np.c_[h,D[ix[:,1],ix[:,0]]]
k=ins(F["x"],F["y"])&(F["v"]<27); o=np.argsort(F["v"][k]); tx,ty,tv=[F[z][k][o] for z in ("x","y","v")]; ZP=32.879435
def ev(a,n,vlim):
    cc=hyb if a=="hyb" else c[a]; k=np.argsort(-cc[:,2])[:n]; cc=cc[k]; m=ZP-2.5*np.log10(np.clip(cc[:,-1],1e-9,None)); T=cKDTree(cc[:,:2])
    def mt(z,sh=(0,0)):
        dd,jj=T.query(np.c_[tx+sh[0],ty+sh[1]],k=6,distance_upper_bound=1.5); used=np.zeros(n+1,bool); used[-1]=True; mm=np.r_[m-z,99]; out=np.full(len(tx),-1); lim=tv<vlim
        for a_ in np.flatnonzero(lim):
            for q in jj[a_]:
                if not used[q] and abs(mm[q]-tv[a_])<1: used[q]=True; out[a_]=q; break
        return out
    o0=mt(np.median((lambda e:e)(m[T.query(np.c_[tx,ty][tv<21.5])[1]]-tv[tv<21.5]))); z=np.median(m[o0[(o0>=0)&(tv<22)]]-tv[(o0>=0)&(tv<22)]); o1=mt(z); f=np.mean([mt(z,s)>=0 for s in((7,5),(-6,8),(9,-7))],0); return o1,f,m-z
for n in ():
    print("list",n); 
    for a in ("hyb","solver","rival","small"):
        o1,f,m=ev(a,n,27); r=len(set(o1[o1>=0])); cp=lambda q:100*((o1[q]>=0).mean()-f[q].mean())/(1-f[q].mean()); e=lambda q:(lambda x:f"{np.median(x):+.3f}({1.4826*np.median(abs(x-np.median(x))):.3f})")(m[o1[q&(o1>=0)]]-tv[q&(o1>=0)])
        o2=ev(a,n,25.)[0]; print(f"  {a:7s} real {r} false {n-r} (to 25: {len(set(o2[o2>=0]))}/{n-len(set(o2[o2>=0]))}) compl 22.5-24 {cp((tv>=22.5)&(tv<24)):.1f} | "+" ".join(f"{l}: {cp((tv>=l)&(tv<l+.5)):.1f}" for l in (21,21.5,22,22.5,23,23.5,24))+f" | err 21-22 {e((tv>21)&(tv<22))} 23-23.5 {e((tv>23)&(tv<23.5))}")
L={}
for n in (4363,7000):
    for a,cc in (("hyb",hyb),("solver",c["solver"])): L[a,n]=cc[np.argsort(-cc[:,2])[:n]]
far=lambda p,q,r=1.5:cKDTree(q[:,:2]).query(p[:,:2])[0]>r
h7,a7,h5,a5=L["hyb",4363],L["solver",4363],L["hyb",7000],L["solver",7000]; rng=np.random.default_rng(3); listed=np.r_[h5[:,:2],a5[:,:2]]
ho=h7[far(h7,a7)]; so=a7[far(a7,h7)]; r=[]
for q in np.r_[ho,ho][:,:2]: t,u=rng.uniform(0,6.283),rng.uniform(3,9); r.append(q+u*np.array([np.cos(t),np.sin(t)]))
r=np.array(r); r=r[ins(r[:,0],r[:,1])]; r=r[far(r,listed,2.)]; r=np.c_[r,np.zeros((len(r),2))]
ap=lambda z:np.c_[z[:,:3],z[:,-1]]; g=[ap(h7[~far(h7,a7)]),ap(ho),ap(so),r]; nm=["shared","hyb only","solver only","random"]; base=np.concatenate(g); lab=np.concatenate([np.full(len(z),i) for i,z in enumerate(g)])
for e in (h5,a5): e=ap(e[far(e,base)]); base=np.r_[base,e]; lab=np.r_[lab,np.full(len(e),9)]
fit={}
for b in (0,1):
    p=M._P[b]; cy,cx=[z//2 for z in p.shape]; h=min(cy,16); p=p[cy-h:cy+h+1,cx-h:cx+h+1]; p=p/p.sum(); G=np.fft.fft2(p); u,vv=np.fft.fftfreq(2*h+1)[:,None],np.fft.fftfreq(2*h+1)[None]; out=np.full(len(base),np.nan)
    for i,j in TL:
        k=np.flatnonzero((base[:,0]>=j)&(base[:,0]<j+128)&(base[:,1]>=i)&(base[:,1]<i+128)); A=np.zeros((len(k)+1,192,192),np.float32); A[-1]=1
        for n_,q in enumerate(k): x,y=base[q,:2]; iy,ix=int(round(y)),int(round(x)); s=np.fft.ifft2(G*np.exp(-2j*np.pi*(u*(y-iy)+vv*(x-ix)))).real; A[n_,32+iy-i-h:32+iy-i+h+1,32+ix-j-h:32+ix-j+h+1]=s
        A=A[:,32:-32,32:-32].reshape(len(k)+1,-1); N=(A@A.T).astype(float); f=np.linalg.solve(N+1e-6*np.eye(len(N))*np.trace(N[:-1,:-1])/len(k),(A@F["obs"][b][i:i+128,j:j+128].ravel()).astype(float)); x,y=base[k,0]-j,base[k,1]-i; ok=(x>10)&(x<117)&(y>10)&(y<117); out[k[ok]]=f[:-1][ok]/(421,881)[b]
    fit[b]=out
def realf(q,vl):
    lim=tv<vl; d,jj=cKDTree(np.c_[tx,ty][lim]).query(q[:,:2],k=5,distance_upper_bound=1.5); mm=np.r_[tv[lim],-99]; m=ZP-2.5*np.log10(np.clip(q[:,3],1e-9,None)); return (abs(mm[jj]-m[:,None])<1).any(1).mean(),(d[:,0]<1.5).mean()
for i,k in enumerate(nm):
    q=(lab==i)&np.isfinite(fit[1]); print(f"{k:12s} n{q.sum()} F555W median {np.median(fit[1][q]):.2f} mean {fit[1][q].mean():.2f} frac<=1 {(fit[1][q]<=1).mean():.3f} | F435W median {np.median(fit[0][q]):.2f} mean {fit[0][q].mean():.2f} frac<=1 {(fit[0][q]<=1).mean():.3f} | true star <24.5 within 1.5 px & 1 mag / any {'%.3f / %.3f'%realf(base[lab==i],24.5)}, <25.5 {'%.3f / %.3f'%realf(base[lab==i],25.5)}")
