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
for n in (4363,7000):
    print("list",n); 
    for a in ("hyb","solver","rival","small"):
        o1,f,m=ev(a,n,27); r=len(set(o1[o1>=0])); cp=lambda q:100*((o1[q]>=0).mean()-f[q].mean())/(1-f[q].mean()); e=lambda q:(lambda x:f"{np.median(x):+.3f}({1.4826*np.median(abs(x-np.median(x))):.3f})")(m[o1[q&(o1>=0)]]-tv[q&(o1>=0)])
        o2=ev(a,n,25.)[0]; print(f"  {a:7s} real {r} false {n-r} (to 25: {len(set(o2[o2>=0]))}/{n-len(set(o2[o2>=0]))}) compl 22.5-24 {cp((tv>=22.5)&(tv<24)):.1f} | "+" ".join(f"{l}: {cp((tv>=l)&(tv<l+.5)):.1f}" for l in (21,21.5,22,22.5,23,23.5,24))+f" | err 21-22 {e((tv>21)&(tv<22))} 23-23.5 {e((tv>23)&(tv<23.5))}")
