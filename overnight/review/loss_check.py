"""Independent checks of catalogue_loss, of net.py's band order, and of score_real.cat_list's peak finding."""
import sys; sys.dont_write_bytecode=True; sys.path[:0]=["/home/alex/noir_ml/mycode/overnight/arch","/home/alex/noir_ml/mycode/overnight/research","/home/alex/noir_ml/mycode"]
import numpy as np, torch
from scipy.ndimage import uniform_filter, maximum_filter
torch.set_num_threads(1); torch.manual_seed(0)
import net as M; from models import catalogue_loss
S=M.S; sd=torch.tensor(S.SIGMA_DET)
# 1. free output map, no network: must recover position, fluxes in the right band and p -> 1; star at the border included
xy=torch.tensor([[10.30,12.80],[0.20,5.60],[20.9,20.1],[22.1,20.4]]); f=torch.tensor([[20.,10.],[5.,30.],[8.,8.],[40.,6.]])*sd; s=torch.zeros(4,dtype=torch.long)
z=torch.zeros(1,9,32,32); z[:,0]=-3.5; z[:,3:5]=1.5; z[:,5]=-1; z.requires_grad_(); opt=torch.optim.Adam([z],.05); c=torch.ones(1,3,32,32)
for k in range(1500): l=catalogue_loss(z,c,s,xy,f); opt.zero_grad(); l.backward(); opt.step()
p=torch.sigmoid(z[0,0]); print("sum of p (4 stars):",round(float(p.sum()),3))
for (x,y),q in zip(xy.tolist(),(f/sd).tolist()):
    i,j=int(y),int(x); a=p[max(i-2,0):i+3,max(j-2,0):j+3]; m=int(a.argmax()); ii=max(i-2,0)+m//a.shape[1]; jj=max(j-2,0)+m%a.shape[1]; o=z[0,:,ii,jj].detach()
    print(f" true x,y {x:.2f},{y:.2f} S/N B,V {q}: claimed by pixel ({jj},{ii}) p={p[ii,jj]:.2f} -> x,y {jj+.5+float(o[1]):.2f},{ii+.5+float(o[2]):.2f}  o[3] (V) {float(torch.sinh(o[3])):.1f}  o[4] (B) {float(torch.sinh(o[4])):.1f}")
# 2. Data: positions, F555W frame: stack observed light at the claimed positions
d=M.Data(patch=96,seed=3); o,t,s,q,f,ins=d.batch(8); k=ins&(f[:,1]>30*sd[1]); ij=q[k].floor().long(); print("bright stars",int(k.sum()),"ideal flux / list flux at floor(q), V:",float((t[s[k],1,ij[:,1],ij[:,0]]/f[k,1]).median()),"B:",float((t[s[k],0,ij[:,1],ij[:,0]]/f[k,0]).median()))
# 3. usable stars per real-frame area for the loss cut
A=.87*2048**2; L=np.load("/home/alex/noir_ml/mycode/m32_starlist.npy"); fv=S.SCALE[1]*S.EXPT*10**(-.4*(L[:,1]-S.ZP[1]))
for c0 in (1.,1.5,2.,2.5,4.): print(f"stars above {c0} x SIGMA_DET in F555W, scored area: {(fv>c0*S.SIGMA_DET[1]).sum()/2048**2*A:.0f}  (F555W < {S.ZP[1]-2.5*np.log10(c0*S.SIGMA_DET[1]/S.SCALE[1]/S.EXPT):.2f})   lists needed: 30471 and 48585")
# 4. peak finding on the 3x3 sum of a sharp probability map: duplicates?
rng=np.random.default_rng(0); P=np.exp(rng.normal(-7,1,(600,600))); yy,xx=np.mgrid[10:590:12,10:590:12]; pr=rng.uniform(.2,1,yy.shape); P[yy,xx]=pr
for sharp,name in ((0,"one pixel holds the star"),(1,"shared 70/30 with a neighbour")):
    Q=P.copy()
    if sharp: Q[yy,xx]=.7*pr; Q[yy,xx+1]=.3*pr
    q=9*uniform_filter(Q,3); pk=(q>=maximum_filter(q,3))&(q>.1); r=9*uniform_filter(pk.astype(float),5)*25/9
    n=np.array([pk[y-2:y+3,x-2:x+3].sum() for y,x in zip(yy.ravel(),xx.ravel())]); print(f"{name}: entries per star in cat_list {n.mean():.2f}, stars listed twice or more {np.mean(n>1):.2f}, max {n.max()}")
