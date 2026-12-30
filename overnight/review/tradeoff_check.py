"""tradeoff_check.py obs|rival VARIANT...   Can smooth light or noise stand in for the added stars at F555W 23-24?
F555W only, my own peak finders. Every variant is drawn with the new starfield.py; only list, FAINT and NOISE change.
 new       new list as delivered
 old       old list, old light, old sky level
 oldlight  old list, FAINT raised until the total variance per pixel before blurring equals `new`
 swap      new list with 23-24 thinned back to the OLD numbers, the removed stars' variance put into FAINT (same power by construction)
 half      as swap, but only half of the excess removed
 noise     as swap, but FAINT unchanged and the pixel noise raised to restore the variance after blurring
obs: peaks in the observed tiles, percentiles.  rival: his method (640 steps) on 256 px tiles, peaks at 5/7/10/15 x 881."""
import sys, importlib.util, time; sys.dont_write_bytecode=True; H="/home/alex/noir_ml/mycode/"; sys.path.insert(0,H)
import os; os.chdir(H)
import numpy as np, torch
from scipy.ndimage import gaussian_filter, maximum_filter, uniform_filter
torch.set_num_threads(1)
from rl_rival import FILES, rd
s=importlib.util.spec_from_file_location("sfn",H+"overnight/sim/new/starfield.py"); S=importlib.util.module_from_spec(s); s.loader.exec_module(S)
NEW=np.load(H+"overnight/sim/new/m32_starlist_v2.npy"); OLD=np.load(H+"m32_starlist.npy"); F0=S.FAINT; N0=S.NOISE; K0=S.SKY; rng=np.random.default_rng(5)
fl=lambda b,m:S.SCALE[b]*S.EXPT*10**(-.4*(m-S.ZP[b])); var=lambda L,b:(fl(b,L[:,b])**2).sum()/2048**2
def thin(frac):
    keep=np.ones(len(NEW),bool)
    for lo in np.arange(23,24,.1):
        i=np.flatnonzero((NEW[:,1]>=lo)&(NEW[:,1]<lo+.1)); o=((OLD[:,1]>=lo)&(OLD[:,1]<lo+.1)).sum(); d=int(max(0,len(i)-o)*frac); keep[rng.choice(i,d,replace=False)]=False
    return NEW[keep],NEW[~keep]
def setup(v):
    L,F,N,K=NEW,list(F0),list(N0),K0
    if v=="old": L,F,K=OLD,[2.5e4,1.8e5],(207.168,385.664)
    if v=="oldlight": L=OLD; m=lambda q,b:var(q[q[:,1]>=22],b); F=[F0[b]+max(0,m(NEW,b)-m(OLD,b)) for b in (0,1)]
    if v in ("swap","half","noise"):
        L,X=thin(.5 if v=="half" else 1.); d=[var(X,b) for b in (0,1)]
        if v=="noise": p=S.np.nan_to_num(S.fits.getdata(H+S.PSFS[1]).astype(float)).squeeze(); p/=p.sum(); N[1]+=d[1]*(p**2).sum()
        else: F=[F[b]+d[b] for b in (0,1)]
    f=f"/tmp/claude-1000/s/196184181618/scratchpad/l_{v}.npy"; np.save(f,L.astype(np.float32)); S.FAINT,S.NOISE,S.SKY=tuple(F),tuple(N),K
    small=S.StarField(stars=f,patch=128,seed=7)
    class Big(S.StarField):
        def scenes(self,n,**k): return super().scenes(min(n,2),**k)
    g=Big(stars=f,patch=256,seed=11); g.ped=small.ped; return g,L,F,N
def real(): r=rd(FILES["f555w"][0]).astype(float)*S.SCALE[1]; return r[:2048,:2048].reshape(8,256,8,256).swapaxes(1,2).reshape(-1,256,256)
CUT=(30,50,80,120,200,350,700)
def pk(t): v=gaussian_filter(t,1.)-gaussian_filter(t,4.); q=v==maximum_filter(v,3); q[:8]=q[-8:]=0; q[:,:8]=q[:,-8:]=0; return np.array([(v[q]>c).sum() for c in CUT],float)
def dip(t): return pk(-t)[:4]                    # peaks of the negative image: smooth light and noise make as many dips as bumps, stars do not
def stat(T): a=np.array([pk(t) for t in T]); d=np.array([dip(t) for t in T]); q=np.percentile(T,(1,5,16,50,84,95,99)); return a.mean(0),a.std(0)/len(T)**.5,d.mean(0),d.std(0)/len(T)**.5,q-q[3]
def rl(im):
    from rl_rival import recipe_psf; import scipy.fft as sf
    b=np.maximum(np.pad(im,32,mode="reflect"),0).astype(np.float32); p=recipe_psf("f555w"); k=np.zeros(b.shape,np.float32); h,w=p.shape; cy,cx=np.unravel_index(p.argmax(),p.shape); k[:h,:w]=p/p.sum(); K=sf.rfft2(np.roll(k,(-cy,-cx),(0,1))); C=K.conj(); x=np.full_like(b,b.mean()); lo=np.float32(1e-6*b.mean())
    for _ in range(FILES["f555w"][4]): x=np.maximum(x*sf.irfft2(sf.rfft2(b/np.maximum(sf.irfft2(sf.rfft2(x)*K,b.shape),lo))*C,b.shape),0)
    return x[32:-32,32:-32].astype(float)
RC=(5,7,10,15,20)
def rc(z):    # z in network units, sky removed by the tile's median
    z=z-np.median(z); k=gaussian_filter(z,.7); q=(k==maximum_filter(k,3))&(k>0); q[:16]=q[-16:]=0; q[:,:16]=q[:,-16:]=0; f=9*uniform_filter(z,3)[q]; return np.array([(f>c*881).sum() for c in RC],float)
if __name__=="__main__":
    np.set_printoptions(precision=2,suppress=True,linewidth=200); mode=sys.argv[1]; t0=time.time()
    if mode=="obs": R=stat(real()); print("real: peaks per tile",R[0].round(1),"dips",R[2].round(1),"percentiles minus median",R[4].round(0))
    else: r=np.load("rl_out/rl_f555w.npy").astype(float)*S.SCALE[1]; R=np.array([rc(r[i:i+256,j:j+256]) for i in range(0,2048,256) for j in range(0,2048,256)]); print("real, rival's frame: per tile above",RC,"sigma",R.mean(0).round(1)); 
    for v in sys.argv[2:]:
        g,L,F,N=setup(v); n=lambda a,b:((L[:,1]>=a)&(L[:,1]<b)).sum(); print(f"{v}: stars 23-24 {n(23,24)}, 24-25 {n(24,25)}; FAINT F555W {F[1]:.3g}, NOISE {N[1]:.0f}")
        if mode=="obs":
            T=np.concatenate([g.scenes(2,plain=True)[0][:,1].numpy() for _ in range(16)]).astype(float); a=stat(T); e=lambda x,sx,y,sy:x/y*np.hypot(sx/x,sy/y)
            print("   peaks real/sim "+" ".join(f"{x:.2f}+-{y:.2f}" for x,y in zip(R[0]/a[0],e(R[0],R[1],a[0],a[1])))+"\n   dips  real/sim "+" ".join(f"{x:.2f}+-{y:.2f}" for x,y in zip(R[2]/a[2],e(R[2],R[3],a[2],a[3])))+"\n   percentiles minus median",a[4].round(0),f" {time.time()-t0:.0f}s",flush=True)
        else:
            o=np.concatenate([g.scenes(2,plain=True)[0][:,1].numpy() for _ in range(3)]); c=[]
            for t in o: c.append(rc(rl(t.astype(float)/S.SCALE[1])*S.SCALE[1]))
            c=np.array(c); m,se=c.mean(0),c.std(0,ddof=1)/len(c)**.5; print("   rival's list, real/sim above",RC,"sigma: "+" ".join(f"{x:.2f}+-{y:.2f}" for x,y in zip(R.mean(0)/m,R.mean(0)/m*np.hypot(se/m,R.std(0)/R.mean(0)/8))),f" {time.time()-t0:.0f}s",flush=True)
