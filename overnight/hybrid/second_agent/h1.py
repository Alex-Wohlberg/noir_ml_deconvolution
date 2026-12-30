"""independent score of the combined method. caches catalogues"""
import sys,pickle; from score import *
ALL=[("cmd_xb_cross","_s10"),("cmd_xb_cross","_s11"),("cmd_sky2_cross","_s10"),("cmd_sky2_cross","_s11")]; H=Path("/home/alex/noir_ml/mycode/overnight/hybrid/small"); CO=np.array(META["f555w"]["corners"])
til=lambda f:np.stack([f[i:i+128,j:j+128] for i,j in CO]).astype(float)
def img(m,s,b):
    if m=="rival": return til(np.load(f"overnight/planted/rl_ast{s}_{b}.npy" if s else f"rl_out/rl_{b}.npy"))
    if m[:2]=="sm": return til(np.mean([np.load(H/f"sm_new_{r}_{s}.npy",mmap_mode="r")[("f435w","f555w").index(b)] for r in (m[2:] or "12")],0))
    a=META[b]["normalization"]["scale_a"]; return np.mean([np.load(R/f"{p}{f'_ast{s}' if s else ''}{r}"/b/"val_recon.npy").astype(float) for p,r in ALL],0).reshape(-1,128,128)/a
def cen(g):
    e=np.zeros((128,128),bool); e[4:-4,4:-4]=True; k,y,x=np.nonzero((g>=maximum_filter(g,(0,3,3)))&(g>0)&e)
    q=lambda l,c,r:np.clip(.5*(l-r)/np.where(l-2*c+r==0,1,l-2*c+r),-.5,.5); return k,y,x,q(g[k,y-1,x],g[k,y,x],g[k,y+1,x]),q(g[k,y,x-1],g[k,y,x],g[k,y,x+1])
def desk(im): return im-np.array([sky_stats(t)[0] for t in im])[:,None,None]
mg=lambda f,b:-2.5*np.log10(np.clip(f,1e-9,None)/META[b]["photometry"]["exptime"])+META[b]["photometry"]["stmag_zp"]
def cats_from(imgs,sig):
    """imgs: {b: tiles}"""
    o={}; 
    for b in B:
        g=gaussian_filter(desk(imgs[b]),(0,.7,.7))
        if b=="f555w": k,y,x,dy,dx=cen(g); o["p"]=np.c_[CO[k,1]+x+dx,CO[k,0]+y+dy]; o["k"]=k
        f=(9*uniform_filter(g,(0,3,3)))[k,y,x]; o["r"+b]=f/sig[b][k]; o["f"+b]=f; o["m"+b]=mg(f,b)
    return o
def frame(a):
    s,sig=a; f=W/f"hc_{s}.pkl"
    if f.exists(): return s,pickle.load(open(f,"rb"))
    c={m:cats_from({b:img(m,s,b) for b in B},sig) for m in ("all4","rival","sm","sm1","sm2")}
    box={b:9*uniform_filter(desk(img("all4",s,b)),(0,3,3)) for b in B}
    for m in ("sm","sm1","sm2"):
        h=dict(c[m]); ti=h["k"]; d,j=cKDTree(c["all4"]["p"]).query(h["p"]); p=np.where((d<=1)[:,None],c["all4"]["p"][j],h["p"]); ix=np.rint(p-np.c_[CO[ti,1],CO[ti,0]]).astype(int).clip(0,127)
        for b in B: h["f"+b]=box[b][ti,ix[:,1],ix[:,0]]; h["m"+b]=mg(h["f"+b],b)
        h["snap"]=np.where(d<=1,j,-1); c["hyb"+m[2:]]=h
    pickle.dump(c,open(f,"wb")); return s,c
