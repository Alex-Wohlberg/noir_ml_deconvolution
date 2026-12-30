from score import *
import glob
R=real_ast(); np.set_printoptions(precision=2,suppress=True,linewidth=170)
tag=sys.argv[1]; seeds=sys.argv[2].split(","); C=[np.load(CACHE/f"{tag}_{s}.npz") for s in seeds]; ar=(2048/1024)**2/len(C)
for key,b in (("b","f435w"),("v","f555w")):
    n=sum(counts(c[key],b) for c in C)*ar; print(b,"cuts",CUTS,"\n real",counts(R[key],b),"\n sim ",n,"\n ratio",counts(R[key],b)/n)
    m=[mf_peaks(c["o_"+b],b) for c in C]; m=np.concatenate(m); r=R["mf_"+b]; print("  matched filter",MF,np.array([(r[:,2]>k).sum()/((m[:,2]>k).sum()*ar) for k in MF]))
    x=np.stack([c["o_"+b] for c in C]); r=rd(FILES[b][0]); T=np.concatenate([tiles(q) for q in x]); print("  power",psd(tiles(r))/psd(T)); print("  pct real",np.percentile(r,PCT),"\n      sim ",np.percentile(x,PCT), "mean",r.mean(),x.mean())
print("real planted, 7s\n",ast_table([(R[f"v{s}"],R["v"],R[f"t{s}"]) for s in (1,2,3,4)],7),"\n 5s\n",ast_table([(R[f"v{s}"],R["v"],R[f"t{s}"]) for s in (1,2,3,4)],5))
P_=[c for c in C if "pv" in c.files]
if P_:
    for k in (7,5): print("sim planted",k,"\n",ast_table([(c["pv"],c["v"],c["ptruth"]) for c in P_],k))
