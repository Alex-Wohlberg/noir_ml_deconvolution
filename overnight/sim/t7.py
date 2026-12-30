"""F555W power near the cut-off, fine rings, darkest and brightest third of the tiles, real vs a simulated set."""
from score import *
np.set_printoptions(precision=0,suppress=True,linewidth=190); tag=sys.argv[1]; b="f555w"; n=128
w=np.outer(np.hanning(n),np.hanning(n)); w/=np.sqrt((w**2).mean()); k=np.hypot(np.fft.fftfreq(n)[:,None],np.fft.fftfreq(n)[None]); E=np.arange(.16,.285,.01)
def f(im,part):
    t=tiles(im,n); m=t.mean((1,2)); q=np.array_split(np.argsort(m),3)[part]; t=t[q]; P=abs(np.fft.fft2((t-np.median(t,(1,2),keepdims=True))*w))**2/n**2*A[b]**2; M=np.median(P,0)/np.log(2); return np.array([M[(k>=a)&(k<a+.01)].mean() for a in E])
r=rd(FILES[b][0]); s=np.concatenate([np.load(CACHE/f"{tag}_{q}.npz")["o_"+b] for q in sys.argv[2].split(",")])
print("k",(E*1000))
for p,nm in ((0,"dark third"),(2,"bright third")): a,c=f(r,p),f(s,p); print(nm,"\n real",a,"\n sim ",c,"\n ratio",(100*a/c),"%")
