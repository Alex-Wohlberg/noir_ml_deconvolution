from h3 import *
A=("hyb","all4","rival","sm"); o={a:run(a,("f555w",),30471) for a in A}; Z={a:zps(a) for a in A}
for lo,hi in ((21,22),(22,22.5),(22.5,23)):
    q=(v>=lo)&(v<hi); L=np.flatnonzero(q&o["all4"]["h"]&~o["hyb"]["h"]); G=np.flatnonzero(q&~o["all4"]["h"]&o["hyb"]["h"]); print(f"{lo}-{hi} n{q.sum()} missed: hyb {np.sum(q&~o['hyb']['h'])} all4 {np.sum(q&~o['all4']['h'])} rival {np.sum(q&~o['rival']['h'])}; lost {len(L)} gained {len(G)}; found by neither hyb nor all4 {np.sum(q&~o['hyb']['h']&~o['all4']['h'])}")
    st=np.concatenate([[0],np.cumsum([len(T[s]["v"]) for s in S])]); why={"no peak within 1.5px":0,"listed, >1 mag bright":0,"listed, >1 mag faint":0,"ranked below list":0}; nb=[]; ctl=[]
    for i in np.flatnonzero(q):
        n0=np.searchsorted(st,i,"right")-1; s=S[n0]; xy=np.r_[T[s]["x"][i-st[n0]],T[s]["y"][i-st[n0]]]; c0=cats[0]["all4"]; k=np.flatnonzero((c0["mf555w"]-Z["all4"]<v[i]+1)&(np.hypot(*(c0["p"]-xy).T)<8)); d=np.hypot(*(c0["p"][k]-xy).T).min() if len(k) else 9.
        ctl.append(d)
        if i in set(L):
            nb.append(d); c=cats[s]["hyb"]; dd=np.hypot(*(c["p"]-xy).T); j=dd.argmin()
            if dd[j]>1.5: why["no peak within 1.5px"]+=1
            elif c["rf555w"][j]<o["hyb"]["th"]: why["ranked below list"]+=1
            else: why["listed, >1 mag bright" if c["mf555w"][j]-Z["hyb"]<v[i] else "listed, >1 mag faint"]+=1
    print("   ",why,f"| real star no more than 1 mag fainter within 3 px: lost {np.mean(np.array(nb)<3):.2f}, all planted {np.mean(np.array(ctl)<3):.2f}; median distance lost {np.median(nb):.1f} px, all {np.median(ctl):.1f}")
