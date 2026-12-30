"""Are the extra real detections stars? Cross-band counterparts, and position relative to bright stars."""
from score import *
import glob
R=real_ast(); C=[dict(np.load(f)) for f in sorted(glob.glob(str(CACHE/"final_new_20[0-7].npz")))]; print(len(C),"sim fields"); scale=4/len(C)
B=((5,7),(7,10),(10,15),(15,30),(30,60))
for key,b,ok,ob in (("b","f435w","v","f555w"),("v","f555w","b","f435w")):
    print(b,"detections; n real / sim(scaled) | with a counterpart >3 sigma in the other filter within 1.0 px: real sim, chance real sim | n with: ratio, n without: ratio")
    sg=-1 if b=="f435w" else 1
    for lo,hi in B:
        o=[]
        for cats in ([(R[key],R[ok])],[(c[key],c[ok]) for c in C]):
            n=w=ch=0
            for a,q in cats:
                s=(a[:,2]>lo*SIG[b])&(a[:,2]<=hi*SIG[b]); T=cKDTree(q[q[:,2]>3*SIG[ob]][:,:2]+np.array(OFF)*sg); xy=a[s][:,:2]; n+=s.sum(); w+=(T.query(xy)[0]<=1.).sum(); ch+=np.mean([(T.query(xy+np.array(k))[0]<=1.).sum() for k in ((7,5),(-6,8),(9,-7))])
            o.append((n,w,ch))
        r,s=o; k=scale; print(f"  {lo}-{hi}: {r[0]} / {s[0]*k:.0f} = {r[0]/s[0]/k:.2f} | {r[1]/r[0]:.3f} {s[1]/s[0]:.3f}, {r[2]/r[0]:.3f} {s[2]/s[0]:.3f} | with {r[1]/s[1]/k:.2f} without {(r[0]-r[1])/(s[0]-s[1])/k:.2f}")
    # radial distribution of 5-10 sigma detections round bright stars
    for blo in (60,):
        rr=np.array([2,3,4,5,6,8,10,13,16,20]); o=[]
        for cats in ([R[key]],[c[key] for c in C]):
            h=0;nb=0
            for a in cats:
                br=a[a[:,2]>blo*SIG[b]*(1 if b=="f435w" else 2)][:,:2]; f=a[(a[:,2]>5*SIG[b])&(a[:,2]<10*SIG[b])][:,:2]; d=cKDTree(f).sparse_distance_matrix(cKDTree(br),20,output_type="ndarray")["v"]; h=h+np.histogram(d,rr)[0]; nb+=len(br)
            o.append(h/nb/(np.pi*np.diff(rr**2))*1000)
        print("  density of 5-10 sigma sources (per 1000 px) round bright stars, r=",rr[1:],"\n   real",o[0].round(2),"\n   sim ",o[1].round(2),"\n   ratio",(o[0]/o[1]).round(2))
