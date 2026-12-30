"""Independent check of the numbers of stars, using only the REAL frame: planted-star completeness and brightness errors turn the rival's
counts into true counts per half magnitude (chance matches and blends of planted stars are inside the test itself)."""
from score import *
R=real_ast(); m=lambda c: ZP["f555w"]-2.5*np.log10(c[:,2]); d=R["v"]; d=d[d[:,2]>5*SIG["f555w"]]; e=np.arange(21,24.61,.3); N=np.histogram(m(d),e)[0].astype(float)
S=[(R[f"v{s}"],R["v"],R[f"t{s}"]) for s in (1,2,3,4)]; M=np.zeros((len(e)-1,len(e)-1)); n=np.zeros(len(e)-1)
for p,c,t in S:
    p=p[p[:,2]>5*SIG["f555w"]]; dd,j=cKDTree(p[:,:2]).query(t[:,:2]); mm=m(p)[j]; c=c[c[:,2]>5*SIG["f555w"]]; d0,j0=cKDTree(c[:,:2]).query(t[:,:2])
    a=np.digitize(t[:,2],e)-1; ok=(a>=0)&(a<len(n)); n+=np.bincount(a[ok],minlength=len(n)); k=ok&(dd<=1.); b=np.digitize(mm,e)-1; g=k&(b>=0)&(b<len(n)); np.add.at(M,(b[g],a[g]),1)
    k=ok&(d0<=1); b=np.digitize(m(c)[j0],e)-1; g=k&(b>=0)&(b<len(n)); np.add.at(M,(b[g],a[g]),-1)
M/=n; w=N.copy()
for _ in range(60): w=w*(M.clip(0).T@(N/np.maximum(M.clip(0)@w,1e-9)))/np.maximum(M.clip(0).sum(0),1e-3)
L=np.load(CODE/"m32_starlist.npy"); print("V bin", e[:-1].round(1)); print("rival's counts ",N.astype(int)); print("recovered frac ",M.clip(0).sum(0).round(2)); print("corrected      ",w.astype(int)); old=np.histogram(L[:,1],e)[0]; print("old list       ",old); print("corrected/old  ",(w/old).round(2))
z=np.load(HERE/"unfold_state.npz"); GV=np.arange(17,28.01,.1); H=z["H"].sum(1); print("unfold so far  ",np.histogram(GV[:-1]+.05,e,weights=H)[0].astype(int), "after iteration",z["k"])
