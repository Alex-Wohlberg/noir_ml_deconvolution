import sys,os,hashlib; sys.path.insert(0,"/home/alex/noir_ml/mycode"); os.chdir("/home/alex/noir_ml/mycode")
import numpy as np, json
from ast_score import D,R
B=("f435w","f555w"); im={}
L=lambda n,b:np.load(R/n/b/"val_recon.npy").reshape(-1,128,128).astype(float)
rms=lambda a,b:np.sqrt(np.mean((a-b)**2)); cc=lambda a,b:np.corrcoef(a.ravel(),b.ravel())[0,1]
for b in B:
    m=json.loads((D/f"m32_fullj_sc_{b}/meta.json").read_text()); a=m["normalization"]["scale_a"]; rl=np.load(f"rl_out/rl_{b}.npy"); rl=np.stack([rl[i:i+128,j:j+128] for i,j in m["corners"]])*a
    N10,N11,O10,O11=[L(n,b) for n in ("cmd_sky2_cross_s10","cmd_sky2_cross_s11","cmd_xb_cross_s10","cmd_xb_cross_s11")]
    print(b,"rms: new10-old10 %.2f new11-old11 %.2f new10-old11 %.2f new11-old10 %.2f | new10-new11 %.2f old10-old11 %.2f"%(rms(N10,O10),rms(N11,O11),rms(N10,O11),rms(N11,O10),rms(N10,N11),rms(O10,O11)))
    print("   corr same pairs",*["%.4f"%cc(*p) for p in ((N10,O10),(N11,O11),(N10,O11),(N11,O10),(N10,N11),(O10,O11))])
    n,o=(N10+N11)/2,(O10+O11)/2; cross=np.mean(((N10-O10)*(N11-O11))); print("   systematic net diff rms %.2f (cov of two independent seeds' differences); total flux new/old %.4f new/rl %.4f; same-flux tile ratio range %.3f-%.3f"%(np.sign(cross)*abs(cross)**.5,n.sum()/o.sum(),n.sum()/rl.sum(),*np.percentile(n.sum((1,2))/o.sum((1,2)),[0,100])), "corr new/rl per tile min %.3f"%min(cc(x,y) for x,y in zip(n,rl)))
    im[b]=n,o,rl
    # zeros, sharpness
    for k,x in (("new",n),("old",o),("rl",rl)): print("   ",k,"zero frac %.4f"%np.mean(x<=1e-3*x.mean()),"std %.1f median %.2f"%(x.std(),np.median(x)))
n4,o4=im["f435w"][0],im["f435w"][1]; n5,o5=im["f555w"][0],im["f555w"][1]
print("filter swap check corr: new435-old435 %.4f new435-old555 %.4f new555-old555 %.4f new555-old435 %.4f"%(cc(n4,o4),cc(n4,o5),cc(n5,o5),cc(n5,o4)))
print("ast-clean at planted stars and all-file integrity")
seen={}
for net in ("sky2","xb"):
  for s in ["",*[f"_ast{k}" for k in range(101,109)]]:
    for r in (10,11):
      for b in B:
        p=R/f"cmd_{net}_cross{s}_s{r}"/b/"val_recon.npy"; x=np.load(p); h=hashlib.md5(p.read_bytes()).hexdigest()
        bad=(~np.isfinite(x)).any() or x.shape[0]!=256 or (x.reshape(256,-1).std(1)==0).any() or h in seen
        if bad: print("BAD",p,x.shape,seen.get(h))
        seen[h]=str(p)
        if s:
            t=np.load(D/f"m32_ast/ast{s[4:]}_stars.npz"); g=(t["v"]<22.5); xi,yi=np.round(t["x"][g]).astype(int),np.round(t["y"][g]).astype(int); full=x.reshape(16,16,128,128).transpose(0,2,1,3).reshape(2048,2048); c=np.load(R/f"cmd_{net}_cross_s{r}"/b/"val_recon.npy").reshape(16,16,128,128).transpose(0,2,1,3).reshape(2048,2048)
            a=json.loads((D/f"m32_fullj_sc_{b}/meta.json").read_text())["normalization"]["scale_a"]; d=sum((full-c)[yi+i,xi+j] for i in range(-2,3) for j in range(-2,3))/a/t["f"+("v" if b=="f555w" else "b")][g]
            if not .8<np.median(d)<1.2 or (r==10 and s in("_ast101","_ast108")): print(net,s,r,b,"median recovered light, stars <22.5: %.3f"%np.median(d))
print(len(seen),"distinct files")
