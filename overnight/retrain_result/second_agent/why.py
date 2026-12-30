from score import *
sig=noise(); r2=(10,11); arms={"new":("new",r2),"old":("old",r2),"rival":("rival",()),"new10":("new",(10,)),"old10":("old",(10,)),"old11":("old",(11,))}
with ProcessPoolExecutor(2) as ex:
    jobs=[(a,s) for a in arms for s in [0]+S]; cats=dict(zip(jobs,ex.map(cat,[(arms[a][0],s,arms[a][1],.7,sig) for a,s in jobs])))
T={s:dict(np.load(D/f"m32_ast/ast{s}_stars.npz")) for s in S}; cl=np.concatenate([T[s]["v"] for s in S]); out={}
for a in arms:
    zp=[]
    for s in S:
        c,t=cats[a,s],T[s]; g=t["v"]<22; k=np.flatnonzero(c["sf555w"]>10); d,j=cKDTree(c["p"][k]).query(np.c_[t["x"],t["y"]][g]); zp.append((c["mf555w"][k][j]-t["v"][g])[d<=1])
    zp=np.median(np.concatenate(zp)); 
    for n in (30471,48585):
        th=np.sort(cats[a,0]["sf555w"])[-n]; st=[]
        for s in S:
            c,t=cats[a,s],T[s]; xy=np.c_[t["x"],t["y"]]; L=cKDTree(c["p"]).query_ball_point(xy,1.5)
            for i,l in enumerate(L):
                l=np.array(l,int); inl=l[c["sf555w"][l]>=th] if len(l) else l
                if len(inl):
                    r=c["mf555w"][inl]-zp-t["v"][i]; r=r[np.argmin(np.hypot(*(c["p"][inl]-xy[i]).T))]; st.append(0 if abs(r)<1 else (1 if r<0 else 2))
                else: st.append(3 if len(l) and (abs(c["mf555w"][l]-zp-t["v"][i])<1).any() else (4 if len(l) else 5))
        out[a,n]=np.array(st)
print("0 found | 1 merged into brighter source | 2 too faint | 3 good peak, ranked below list | 4 only a weak peak | 5 no peak")
for n in (30471,48585):
    for lo,hi in ((22.5,23),(23,23.5),(23.5,24),(22.5,24)):
        q=(cl>=lo)&(cl<hi)
        for a in arms: print(n,lo,hi,f"{a:6s}",np.round(100*np.bincount(out[a,n][q],minlength=6)/q.sum(),1))
    q=(cl>=22.5)&(cl<24); f={a:out[a,n][q]==0 for a in arms}
    print("list",n,"stars whose found/missed status differs, %:",{p:round(100*np.mean(f[p[0]]!=f[p[1]]),1) for p in (("new","old"),("new10","old10"),("new10","old11"),("old10","old11"),("new","rival"),("old","rival"))})
    print("  missed by new+old+rival %.1f ; missed by new %.1f ; of new's misses also missed by old %.2f, by rival %.2f"%(100*np.mean(~f["new"]&~f["old"]&~f["rival"]),100*np.mean(~f["new"]),np.mean(~f["old"][~f["new"]]),np.mean(~f["rival"][~f["new"]])))
# clean catalogue overlap and bright star check, colour check on planted stars
for a in ("new","old","rival"):
    c=cats[a,0]; o=[]
    for s in S:
        c,t=cats[a,s],T[s]; k=np.flatnonzero((c["sf555w"]>=5)&(c["sf435w"]>=3)); d,j=cKDTree(c["p"][k]).query(np.c_[t["x"],t["y"]]); g=(d<1.5)&(abs(c["mf555w"][k][j]-t["v"])<1); o.append(np.c_[t["v"],np.where(g,(c["mf435w"]-c["mf555w"])[k][j]-t["b"]+t["v"],np.nan),t["b"]-t["v"]])
    o=np.concatenate(o); print(a,"colour err median/nMAD",*[f"{l:.1f}: {np.nanmedian(x):+.3f}/{1.4826*np.nanmedian(abs(x-np.nanmedian(x))):.3f}" for l in (21,22,22.5,23,23.5) for x in [o[(o[:,0]>=l)&(o[:,0]<l+.5),1]]])
rl=cats["rival",0]; k=np.flatnonzero(rl["mf555w"]<19)
for a in ("new","old"):
    c=cats[a,0]; x=[c["ff555w" if "ff555w" in c else "f555w"][l].sum() if len(l) else 0 for l in cKDTree(c["p"]).query_ball_point(rl["p"][k],1.5)]; print(a,"bright <19 (instrument mag) with <70% rival light:",int(np.sum(np.array(x)/rl["f555w"][k]<.7)),"of",len(k))
