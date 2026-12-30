"""How far do the planted colours of frames 1-4 and of frame 91 cover the real ones? Effective size of the F555W 22.5-24 sample after weighting planted stars to the new list's colours."""
import numpy as np
D="/home/alex/noir_ml/global/ml-decon/data/m32_ast/"; new=np.load("/home/alex/noir_ml/mycode/overnight/sim/new/m32_starlist_v2.npy"); T=[np.load(D+f"ast{s}_stars.npz") for s in (1,2,3,4)]; v=np.concatenate([t["v"] for t in T]); c=np.concatenate([t["b"] for t in T])-v
E=np.array([-9,-.1,.1,.3,.5,.7,9])
for lo in (22.5,23,23.5):
    a=c[(v>=lo)&(v<lo+.5)]; k=(new[:,1]>=lo)&(new[:,1]<lo+.5); b=(new[:,0]-new[:,1])[k]; p,q=np.histogram(a,E)[0],np.histogram(b,E)[0]/k.sum(); w=np.where(p>0,q*len(a)/np.maximum(p,1),0)
    print(f"{lo}: planted share per colour bin {np.round(p/len(a),2)} new list {np.round(q,2)}  list colours with < 10 planted stars: {q[p<10].sum():.2f}  effective n {(p*w).sum()**2/(p*w**2).sum():.0f} of {len(a)}")
