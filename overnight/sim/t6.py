"""Clustering: are real stars spread like random points? Pair counts of >15 sigma F555W sources, real vs sim, relative to random; and counts in 128 px tiles."""
from score import *
R=real_ast()["v"]; np.set_printoptions(precision=3,suppress=True,linewidth=170); tag=sys.argv[1]; S=[np.load(CACHE/f"{tag}_{s}.npz")["v"] for s in sys.argv[2].split(",")]
rr=np.array([3,4,5,6,8,10,14,20,30,45,64])
def pairs(p,n):
    d=cKDTree(p).sparse_distance_matrix(cKDTree(p),64,output_type="ndarray"); d=d["v"][d["i"]<d["j"]]; return np.histogram(d,rr)[0]/(len(p)**2/2/n**2*np.pi*np.diff(rr**2))
for lo,hi in ((15,60),(30,1e9),(7,15)):
    g=lambda c:c[(c[:,2]>lo*SIG["f555w"])&(c[:,2]<hi*SIG["f555w"])][:,:2]; blocks=[g(R)[(g(R)[:,0]//1024==i)&(g(R)[:,1]//1024==j)]%1024 for i in (0,1) for j in (0,1)]
    a=np.mean([pairs(b,1024) for b in blocks],0); b=np.mean([pairs(g(c),1024) for c in S],0); print(f"{lo}-{hi} sigma: pair excess r=",rr[1:],"\n  real",a,"\n  sim ",b)
    h=lambda p,n:np.histogram2d(p[:,1],p[:,0],bins=n//128,range=[[0,n]]*2)[0]; H=h(g(R),2048); loc=H-gaussian_filter(H,2); K=np.stack([h(g(c),1024) for c in S]); print("  counts per 128 px tile: real mean %.1f variance/mean %.2f (gradient removed %.2f); sim %.1f, %.2f"%(H.mean(),H.var()/H.mean(),loc.var()/H.mean()/(1-1/(4*np.pi*4)),K.mean(),K.var()/K.mean()))
