"""width of REAL stars against PLANTED stars, same selection (rival list, isolated), same window"""
from h1 import *; from rl_rival import rd,FILES; import ast_make as K
from scipy.ndimage import shift as sh
cats={s:pickle.load(open(W/f"hc_{s}.pkl","rb")) for s in [0]+S}; ob0={b:rd(FILES[b][0]) for b in B}
def stack(im,p,f,rmax=9):
    y,x=np.indices((2*rmax+1,)*2)-rmax; r=np.hypot(y,x); o=[]
    for q,g in zip(p,f):
        iy,ix=int(round(q[1])),int(round(q[0]))
        if min(iy,ix)<12 or max(iy,ix)>2035: continue
        t=sh(im[iy-11:iy+12,ix-11:ix+12],(iy-q[1],ix-q[0]),order=3)[2:-2,2:-2]; o.append((t-np.median(t[r>7]))/g)
    o=np.array(o); n=len(o); w=lambda m:(lambda z:z[r<=1.5].sum()/z[r<=4].sum())(np.median(m,0)); e=np.std([w(o[np.random.default_rng(i).integers(0,n,n)]) for i in range(40)]); return w(o),e,n
def iso(c,p,m,dm=2.5,rad=6):
    T=cKDTree(c["p"]); return np.array([all((np.hypot(*(c["p"][k]-q))<1.2) or c["mf555w"][k]>g+dm for k in T.query_ball_point(q,rad)) for q,g in zip(p,m)])
def pw(w,b):
    p,cy,cx=K.stamp(b); y,x=np.indices(p.shape); q=p*(np.hypot(y-cy,x-cx)<6); my,mx=(q*y).sum()/q.sum(),(q*x).sum()/q.sum()
    from scipy.ndimage import map_coordinates
    z=map_coordinates(p,[my+(y-my)/w,mx+(x-mx)/w],order=3); z=sh(z,(cy-my,cx-mx),order=3); r=np.hypot(y-cy,x-cx); z=z-np.median(z[(r>7)&(r<12)]); return z[r<=1.5].sum()/z[r<=4].sum()
sens={b:(pw(1.03,b)-pw(.97,b))/.06 for b in B}; zp=.092
for lo,hi in ((19,20),(20,21),(21,21.7)):
    c=cats[0]["rival"]; k=np.flatnonzero((c["mf555w"]-zp>=lo)&(c["mf555w"]-zp<hi)&(c["rf555w"]>7)); k=k[iso(c,c["p"][k],c["mf555w"][k])]; R0={b:stack(ob0[b],c["p"][k],c["f"+b][k]) for b in B}
    pl={b:[] for b in B}
    for s in S:
        t=np.load(D/f"m32_ast/ast{s}_stars.npz"); c=cats[s]["rival"]; g=np.flatnonzero((t["v"]>=lo)&(t["v"]<hi)); d,j=cKDTree(c["p"]).query(np.c_[t["x"],t["y"]][g]); j=j[(d<1)&(abs(c["mf555w"][j]-zp-t["v"][g])<.3)]; j=j[iso(c,c["p"][j],c["mf555w"][j])]
        for b in B: pl[b].append((s,j))
    for b in B:
        y,x=np.indices((19,19))-9; r=np.hypot(y,x); o=[]
        for s,j in pl[b]:
            im=rd(D/f"m32_ast/ast{s}_{b}.fits"); c=cats[s]["rival"]
            for q,g in zip(c["p"][j],c["f"+b][j]):
                iy,ix=int(round(q[1])),int(round(q[0]))
                if min(iy,ix)<12 or max(iy,ix)>2035: continue
                tt=sh(im[iy-11:iy+12,ix-11:ix+12],(iy-q[1],ix-q[0]),order=3)[2:-2,2:-2]; o.append((tt-np.median(tt[r>7]))/g)
        o=np.array(o); w=lambda m:(lambda z:z[r<=1.5].sum()/z[r<=4].sum())(np.median(m,0)); e=np.std([w(o[np.random.default_rng(i).integers(0,len(o),len(o))]) for i in range(40)])
        print(f"{lo}-{hi} {b}: concentration real {R0[b][0]:.4f}+-{R0[b][1]:.4f} (n{R0[b][2]}) planted {w(o):.4f}+-{e:.4f} (n{len(o)}) -> real wider by {100*(R0[b][0]-w(o))/sens[b]:+.1f}+-{100*abs(np.hypot(R0[b][1],e)/sens[b]):.1f} %",flush=True)
