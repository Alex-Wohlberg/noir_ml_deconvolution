"""How visible is the whole-pixel rounding of `ideal`?  dchi2 between a PSF at its true sub-pixel place and the best single-pixel
star with free flux, for real noise (starfield.py constants), per band and magnitude. Also flux bias of the best single pixel."""
import sys; sys.dont_write_bytecode=True; sys.path.insert(0,"/home/alex/noir_ml/mycode")
import numpy as np
from astropy.io import fits
M="/home/alex/noir_ml/mycode/"; PS=("psf_m32_v2_centred.fits","psf_m32v_v2_centred.fits"); SC=(.745,.9224); NO=(1000.,1500.); FA=(2.5e4,1.8e5); SL=(2.79,3.46); ZP=(24.57534891938532,25.199960712395324)
N=64; ky,kx=np.fft.fftfreq(N)[:,None],np.fft.fftfreq(N)[None]; rng=np.random.default_rng(0)
L=np.load(M+"m32_starlist.npy")
for b in (1,0):
    p=np.nan_to_num(fits.getdata(M+PS[b]).astype(float)).squeeze(); print("psf stamp",p.shape); p/=p.sum(); q=np.zeros((N,N)); h,w=p.shape
    c0,c1=h//2,w//2; r=min(31,c0,c1); q[:2*r+1,:2*r+1]=p[c0-r:c0+r+1,c1-r:c1+r+1]; q=np.roll(q,(-r,-r),(0,1)); O=np.fft.fft2(q)
    if b: O=O*(np.hypot(ky,kx)<.26)
    mt=abs(O[0,:33]); print(("F435W","F555W")[b],"MTF at 0.125/0.25/0.375/0.5 cyc/px",[round(float(mt[i]/mt[0]),4) for i in (8,16,24,32)])
    f=lambda v:SC[b]*1279*10**(-.4*(v-ZP[b]))
    sh=rng.random((400,2))-.5; img=lambda dx,dy:np.fft.ifft2(O*np.exp(-2j*np.pi*(kx*dx+ky*dy))).real; P0=img(0,0)
    for v in (18.5,19.5,20.5,21.5,22.5,23,23.5,24):
        F=f(v); d2=[];bias=[]
        for dx,dy in sh:
            T=img(dx,dy); var=NO[b]+SL[b]*F*np.clip(T,0,None); W=1/var; a=(W*T*P0).sum()/(W*P0*P0).sum(); d2.append((W*(F*T-a*F*P0)**2).sum()); bias.append(a)
        # with unresolved starlight as extra noise (white before blurring), in Fourier
        conf=(f(L[L[:,1]>=24.5][:,b])**2).sum()/2048**2+FA[b]; Pk=NO[b]+conf*abs(O)**2; use=(np.hypot(ky,kx)>0)&(abs(O)>0); d3=[]
        for dx,dy in sh: 
            D=O*(np.exp(-2j*np.pi*(kx*dx+ky*dy))-1); d3.append((F**2*abs(D)**2/Pk)[use].sum()/N**2)
        print(f"  mag {v}: flux {F:9.0f}  dchi2 best single pixel vs truth: median {np.median(d2):9.1f} (photon+read) {np.median(d3):9.1f} (+ unresolved light, no photon noise)  single-pixel flux/true: median {np.median(bias):.3f} p5 {np.percentile(bias,5):.3f}")
