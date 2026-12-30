from unfold import *
R=real_ast(); np.set_printoptions(precision=2,suppress=True,linewidth=170)
C=[dict(np.load(CACHE/f"old_{s}.npz")) for s in range(4)]
for key,b in (("v","f555w"),("b","f435w")):
    r=R[key]; g=(half(r[:,0],r[:,1])==0)&(r[:,2]>4.5*SIG[b]); a=meas(r[g],b); s=[meas(c[key][c[key][:,2]>4.5*SIG[b]],b) for c in C]; e=np.arange(19,24.6,.5)
    print(b,"real/sim per half mag",2*np.histogram(a[0],e)[0]/np.histogram(np.concatenate([q[0] for q in s]),e)[0]); print("  hess sums",hess(*a).sum()*2, sum(hess(*q).sum() for q in s))
H=grid(np.load(CODE/"m32_starlist.npy")); f,e=update(H,C,R); H2=H*f; p=lambda Q:np.array([Q[(GV[:-1]>=a-.01)&(GV[:-1]<a+.49)].sum() for a in np.arange(19,25,.5)]); print(p(H).astype(int)); print(p(H2)/p(H))
i=np.searchsorted(GV,21.35); print("V=21.35 colours",GC[:-1].round(1)); print(H[i].astype(int)); print(f[i])
o=compare(C,0,R)
for b in BANDS: print(b,"PSD network units real",(o["psd_real_"+b]*A[b]**2).round(0),"sim",(o["psd_sim_"+b]*A[b]**2).round(0)); q,kk=otf2(BANDS.index(b)); print("  otf^2",[q[(kk>=x)&(kk<x+.05)].mean().round(3) for x in np.arange(.02,.3,.05)])
