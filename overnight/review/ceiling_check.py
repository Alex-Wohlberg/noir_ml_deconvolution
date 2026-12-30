"""What fills an equal-size list?  Same ideal-observer idea as ceil2.py but asks: (1) how the best score moves with the assumed
unresolved light and star counts, (2) the best score if ranking uses P(star) with the KNOWN brightness prior (Eddington-corrected) rather than noisy flux."""
import sys; sys.dont_write_bytecode=True; sys.path.insert(0,"/home/alex/noir_ml/mycode")
import numpy as np
from astropy.io import fits
M="/home/alex/noir_ml/mycode/"; L=np.load(M+"m32_starlist.npy"); rng=np.random.default_rng(1); N=64
ky,kx=np.fft.fftfreq(N)[:,None],np.fft.fftfreq(N)[None]; area=(120/128)**2*(2038/2048)**2
def O(b):
    p=np.nan_to_num(fits.getdata(M+("psf_m32_v2_centred.fits","psf_m32v_v2_centred.fits")[b]).astype(float)).squeeze(); p/=p.sum(); q=np.zeros((N,N)); q[:31,:31]=p; q=np.fft.fft2(np.roll(q,(-15,-15),(0,1))); return q*(np.hypot(ky,kx)<.26) if b else q
SC=(.745,.9224); ZP=(24.57534891938532,25.199960712395324); NO=(1000.,1500.); FA=(2.5e4,1.8e5); fl=lambda b,m:SC[b]*1279*10**(-.4*(m-ZP[b]))
def sig(b,fa,cnt,faint=25.):
    o=O(b); conf=cnt*(fl(b,L[L[:,1]>=faint][:,b])**2).sum()/2048**2+FA[b]*fa; Pk=NO[b]+conf*abs(o)**2; u=(np.hypot(ky,kx)>0)&(abs(o)>0); return 1/np.sqrt((abs(o)**2/Pk)[u].sum()/N**2)
v=L[:,1]
for n,l in ((25644,"7s"),(40723,"5s")):
    for cnt in (1.,1.2,1.4):
        o=[]
        for fa in (0,.5,1.,1.5):
            s=[sig(b,fa,cnt) for b in (0,1)]; w=np.where(v>21.8,cnt,1.)*area; r=[]
            for two in (False,True):
                f=fl(1,v); e=s[1]/f
                if two: e=1/np.sqrt((f/s[1])**2+(fl(0,L[:,0])/s[0])**2)
                me=f*(1+e*rng.standard_normal(len(f))); i=np.argsort(-me); th=me[i][np.searchsorted(np.cumsum(w[i]),n)]; ok=(me>=th)&(abs(2.5*np.log10(np.maximum(me,1e-9)/f))<1); r.append(np.mean([ok[(v>=a)&(v<a+.25)].mean() for a in np.arange(22.5,24,.25)]))
            o.append(f"light x{fa}: V only {r[0]:.3f} V+B, colour known {r[1]:.3f}")
        print(l,"faint counts x",cnt," | ".join(o),flush=True)
