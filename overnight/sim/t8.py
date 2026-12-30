"""Mean F435W - F555W position offset of bright sources in the rival-method images, real vs simulated; and of the observed images themselves."""
from score import *
import glob
R=real_ast(); fs=sorted(glob.glob(str(CACHE/"final_new_20[0-7].npz"))); C=[np.load(f) for f in fs]
def off(v,b,vc=30,bc=20):
    p=b[b[:,2]>bc*SIG["f435w"]][:,:2]; q=v[v[:,2]>vc*SIG["f555w"]][:,:2]; d,j=cKDTree(p).query(q); k=d<2; e=p[j[k]]-q[k]; return np.r_[e.mean(0),e.std(0)/k.sum()**.5,k.sum()]
print("deconvolved: real",off(R["v"],R["b"]).round(3)); o=np.array([off(c["v"],c["b"]) for c in C]); print("             sim ",o[:,:2].mean(0).round(3),"+-",(o[:,:2].std(0)/len(o)**.5).round(3))
def obs(v,b):
    n=len(v); k=np.hypot(np.fft.fftfreq(n)[:,None],np.fft.fftfreq(n)[None]); g=(k>.03)&(k<.15); a=np.fft.fft2(v-np.median(v)); c=np.fft.fft2(b-np.median(b)); P=c*a.conj()*g/np.maximum(abs(a)*abs(c),1e-9); fy,fx=np.fft.fftfreq(n)[:,None]*np.ones((1,n)),np.fft.fftfreq(n)[None]*np.ones((n,1)); ph=np.angle(P); w=g*(abs(P)>0)
    M=np.array([[(fx*fx*w).sum(),(fx*fy*w).sum()],[(fx*fy*w).sum(),(fy*fy*w).sum()]]); return -np.linalg.solve(M,[(fx*ph*w).sum(),(fy*ph*w).sum()])/2/np.pi
r={b:rd(FILES[b][0]) for b in BANDS}; print("observed images, phase of the cross spectrum (x,y): real quadrants",[obs(r["f555w"][i:i+1024,j:j+1024],r["f435w"][i:i+1024,j:j+1024]).round(3).tolist() for i in (0,1024) for j in (0,1024)]); print("   sim",[obs(c["o_f555w"].astype(float),c["o_f435w"].astype(float)).round(3).tolist() for c in C[:4]])
