"""p1.py FRAME VARIANT : altered planted input -> small nets (both) and rival. VARIANT w0.97 w1.03 w1.00 or noB"""
import sys,os; os.environ["RL_WORKERS"]="1"; sys.dont_write_bytecode=True; sys.path[:0]=["/home/alex/noir_ml/mycode/overnight/sim","/home/alex/noir_ml/mycode"]
from simlib import *; import torch, ab_net as M, ast_make as K, time; from scipy.ndimage import map_coordinates; torch.set_num_threads(2)
O="/tmp/claude-1000/s/196184181618/scratchpad/agent_sky2/"; s=int(sys.argv[1]); var=sys.argv[2]; t=dict(np.load(D/f"m32_ast/ast{s}_stars.npz")); st0=K.stamp; t0=time.time()
def wide(w):
    def f(b):
        p,cy,cx=st0(b); y,x=np.indices(p.shape); q=p/p.sum(); r=np.hypot(y-cy,x-cx)<6; my,mx=(q*y*r).sum()/(q*r).sum(),(q*x*r).sum()/(q*r).sum()
        z=map_coordinates(p,[my+(y-my)/w,mx+(x-mx)/w],order=3,mode="constant"); R=np.hypot(y-cy,x-cx)<=16; return z/z[R].sum()*p[R].sum(),cy,cx
    return f
raw={b:rd(D/f"m32_ast/ast{s}_{b}.fits") for b in BANDS}
for b,k in (("f435w","fb"),("f555w","fv")):
    base=None
    if var[0]=="w" and float(var[1:])!=1:
        K.stamp=st0; r0=K.render(b,t["x"],t["y"],t[k]); K.stamp=wide(float(var[1:])); raw[b]=raw[b]+K.render(b,t["x"],t["y"],t[k])-r0; K.stamp=st0
    if var=="noB" and b=="f435w": raw[b]=raw[b]-K.render(b,t["x"],t["y"],t[k])
def rlw(b,p,n,W=2):
    b=np.maximum(b,0).astype(np.float32); k=np.zeros(b.shape,np.float32); h,w=p.shape; cy,cx=np.unravel_index(p.argmax(),p.shape); k[:h,:w]=p/p.sum(); K_=sf.rfft2(np.roll(k,(-cy,-cx),(0,1)),workers=W); C=K_.conj(); x=np.full_like(b,b.mean()); lo=np.float32(1e-6*b.mean())
    for _ in range(n): m=sf.irfft2(sf.rfft2(x,workers=W)*K_,b.shape,workers=W); x=np.maximum(x*sf.irfft2(sf.rfft2(b/np.maximum(m,lo),workers=W)*C,b.shape,workers=W),0)
    return x
with torch.no_grad():
    x=M.filters(torch.tensor(np.stack([A[b]*(raw[b]-MED[b])+TGT[b] for b in BANDS]),dtype=torch.float32)[None]); H=x.shape[-2]; out=0
    for r in (1,2):
        c=torch.load(CACHE/f"ab_new_{r}.pt",weights_only=False); n=M.Net(); n.load_state_dict(c["e"]); n.eval(); o=[]
        for i in range(0,H,256): a,e=max(0,i-24),min(H,i+280); o.append(M.flux(n(x[:,:,a:e]))[0,:,i-a:i-a+256])
        o=torch.cat(o,1).numpy(); out=out+.5*np.stack([o[b]*float(M.S0.SIGMA_DET[b])/M.S0.SCALE[b] for b in (0,1)])
np.save(O+f"p_sm_{s}_{var}.npy",out.astype(np.float32)); del x,o; print("net",time.time()-t0,flush=True)
for b in (("f435w",) if var in("noB","w1.00") else BANDS):
    np.save(O+f"p_rl_{s}_{var}_{b}.npy",rlw(np.pad(raw[b],32,mode="reflect"),recipe_psf(b),FILES[b][4])[32:-32,32:-32]); print(b,time.time()-t0,flush=True)
