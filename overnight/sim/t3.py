"""Noise: level, tile-to-tile spread, dependence on local level, neighbour correlation, tails. F435W has power to the corner; F555W is cut at .27."""
from score import *
import glob
np.set_printoptions(precision=2,suppress=True,linewidth=170)
C=[np.load(CACHE/f"old_{s}.npz") for s in range(4)]
for b in BANDS:
    r=rd(FILES[b][0]); s=np.concatenate([np.load(CACHE/f"old_{q}.npz")["o_"+b] for q in range(4)])
    n=64; w=np.outer(np.hanning(n),np.hanning(n)); w/=np.sqrt((w**2).mean()); k=np.hypot(np.fft.fftfreq(n)[:,None],np.fft.fftfreq(n)[None])
    for name,im in (("real",r),("sim",s)):
        t=tiles(im,n); med=np.median(t,(1,2)); P=abs(np.fft.fft2((t-med[:,None,None])*w))**2/n**2; g=(k>.42) if b=="f435w" else (k>.2)&(k<.25)
        hf=np.median(P[:,g],1)/np.log(2); q=np.argsort(med); print(b,name,"high-frequency power: median",np.median(hf).round(0),"16-84%",np.percentile(hf,[16,84]).round(0),"by level quartile",[np.median(hf[z]).round(0) for z in np.array_split(q,4)],"level quartiles",[np.median(med[z]).round(0) for z in np.array_split(q,4)])
        if b=="f435w":
            Z=np.fft.ifft2(np.fft.fft2(im[:1024,:1024])*(np.hypot(np.fft.fftfreq(1024)[:,None],np.fft.fftfreq(1024)[None])>.36)).real; d=im[:1024,:1024]; faint=(uniform_filter(d,9)<np.percentile(uniform_filter(d,9),30)); z=Z[faint]; mad=1.4826*np.median(abs(z)); print("   high-pass noise in the emptiest 30%: sigma",mad.round(2),"beyond 3,4,5 sigma per 1e4 px",[(abs(z)>m*mad).mean()*1e4 for m in (3,4,5)])
            Pm=np.median(P,0); ax=np.r_[Pm[0,24:33].mean(),Pm[24:33,0].mean(),np.mean([Pm[i,j] for i in range(20,33) for j in range(20,33)])]; print("   power along x, y, diagonal near the limit",ax/np.log(2))
