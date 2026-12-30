from h3 import *
import h3
for s in [0]+S:
    c=cats[s]["all4"]; im=desk(img("all4",s,"f555w")); bx=9*uniform_filter(im,(0,3,3)); k=c["k"]; ix=np.rint(c["p"]-np.c_[CO[k,1],CO[k,0]]).astype(int).clip(0,127); c["mf555w"]=mg(bx[k,ix[:,1],ix[:,0]],"f555w")
Z={a:zps(a) for a in ("hyb","all4","rival")}; print("all4 now with the same unsmoothed 3x3 box as hyb",Z)
for nm,bs,n in LST:
    for dm in (1.,.75,.5): q={a:run(a,bs,n,zp=Z[a],dm=dm) for a in Z}; print(nm,dm,"mag: hyb-all4",diff(q["hyb"],q["all4"],P),"hyb-rival",diff(q["hyb"],q["rival"],P))
    q={a:run(a,bs,n,zp=Z[a]) for a in Z}; iso=P&np.all([q[a]["d0"]>3 for a in Z],0); print("   isolated n",iso.sum(),diff(q["hyb"],q["all4"],iso),"| within 3px of a listed star",diff(q["hyb"],q["all4"],P&~iso))
    # one-to-one: planted star's source must not be a source already in the clean list (within 1 px, same light within .3 mag)
