from score import *
im={(a,b,r):image(m,0,b,rr) for b in B for a,m,r,rr in (("new10","new",0,(10,)),("new11","new",0,(11,)),("old10","old",0,(10,)),("old11","old",0,(11,)),("rival","rival",0,()))}
for b in B:
    P=META[b]["photometry"]; box=lambda x,n:(n*n*uniform_filter(x-np.array([sky_stats(t)[0] for t in x])[:,None,None],(0,n,n)))
    v=image("rival",0,"f555w",()); f5=box(v,5); k=np.nonzero((v>=maximum_filter(v,(0,7,7)))); mg=-2.5*np.log10(np.clip(f5[k],1e-9,None)/META["f555w"]["photometry"]["exptime"])+META["f555w"]["photometry"]["stmag_zp"]
    q=(k[1]>4)&(k[1]<123)&(k[2]>4)&(k[2]<123); R0=box(im["rival",b,0],5)
    for lo,hi in ((0,19),(19,20),(20,21)):
        s=q&(mg>=lo)&(mg<hi); print(b,lo,hi,"n",s.sum(),*[f"{a}: <70% {np.sum(r<.7)}, median {np.median(r):.3f};" for a in ("new10","new11","old10","old11") for r in [(box(im[a,b,0],5)[k]/R0[k])[s]]])
