"""How much of the list is really determined? Two other skies that differ where the data cannot resolve:
 smooth  numbers between F555W 23.2 and 25 smoothed over 0.35 mag (same total), unresolved light unchanged
 stars   no unresolved light at all; instead more stars fainter than F555W 24 (x1.6)"""
from unfold import *
R=real_ast(); np.set_printoptions(precision=2,suppress=True,linewidth=170); H=np.load(HERE/"density_v2.npz")["H"]; V=GV[:-1]
n=H.sum(1); ln=np.log(np.maximum(n,1)); s=np.exp(gaussian_filter(ln,3.5)); k=(V>23.15)&(V<24.95); s[k]*=n[k].sum()/s[k].sum(); Hs=H.copy(); Hs[k]*=(s/n)[k,None]
Ht=H.copy(); Ht[V>23.95]*=1.6
for tag,h,f in (("vsmooth",Hs,(3.0e4,1.03e5)),("vstars",Ht,(0.,0.))):
    C=simulate(tag,draw(h,1),f,[300,301,302,303]); o=compare(C,None,R); print(f"--- {tag}: {h.sum():.0f} stars; per 0.5 mag from 23: {[int(h[(V>=a-.01)&(V<a+.49)].sum()) for a in np.arange(23,25.6,.5)]}")
    for q in ("rl_f435w","rl_f555w","mf_f435w","mf_f555w","psd_f435w","psd_f555w"): print(f"  {q:10s}",o[q])
    for b in BANDS: x=np.percentile(np.stack([c["o_"+b] for c in C]),PCT); r=np.percentile(rd(FILES[b][0]),PCT); print("  percentiles minus median, real",(r-r[3]).round(0),"sim",(x-x[3]).round(0))
    sys.stdout.flush()
