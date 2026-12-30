"""Figure: number of stars per half magnitude and the simulated CMD, old and new list, beside the rival-method catalogue of the real frame."""
from score import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R=real_ast()["v"]; C=[np.concatenate([np.load(CACHE/f"final_{t}_{s}.npz")["v"] for s in range(100,104)]) for t in ("old","new")]; L=[np.load(CODE/"m32_starlist.npy"),np.load(HERE/"new/m32_starlist_v2.npy")]
f,a=plt.subplots(1,4,figsize=(17,5)); e=np.arange(19,26.01,.25)
for l,c,n in zip(L,("tab:orange","tab:blue"),("old","new")): a[0].step(e[:-1],np.histogram(l[:,1],e)[0],where="post",color=c,label=n+" star list")
a[0].set(yscale="log",xlabel="F555W (catalogue magnitudes)",ylabel="stars per 0.25 mag per frame"); a[0].legend()
for ax,c,t in zip(a[1:],(R,*C),("real frame, rival's method","old sky, rival's method","new sky, rival's method")):
    k=(c[:,2]>7*SIG["f555w"])&(c[:,3]>3*SIG["f435w"]); m=ZP["f555w"]-2.5*np.log10(c[k,2]); q=ZP["f435w"]-2.5*np.log10(c[k,3])-m; ax.hist2d(q,m,bins=(np.arange(-1,2,.05),np.arange(19,24.2,.06)),cmap="magma_r",norm=matplotlib.colors.LogNorm(1,60)); ax.invert_yaxis(); ax.set(title=f"{t} ({k.sum()})",xlabel="F435W - F555W",ylabel="F555W")
f.tight_layout(); f.savefig(HERE/"sky_cmd.png",dpi=85)
