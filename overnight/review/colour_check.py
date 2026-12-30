"""Planted-star colours against the new training list and the real catalogue, and what a too-blue star is worth to a two-filter network
that is judged on the F555W list only. Real colours: rival's catalogue (cmd_catalogues.npz), brighter than F555W 23 only."""
import sys; sys.dont_write_bytecode=True; sys.path.insert(0,"/home/alex/noir_ml/mycode")
import numpy as np
from astropy.io import fits
M="/home/alex/noir_ml/mycode/"; D="/home/alex/noir_ml/global/ml-decon/data/m32_ast/"
new=np.load(M+"overnight/sim/new/m32_starlist_v2.npy"); old=np.load(M+"m32_starlist.npy")
T=[np.load(D+f"ast{s}_stars.npz") for s in (1,2,3,4)]; pv=np.concatenate([t["v"] for t in T]); pc=np.concatenate([t["b"] for t in T])-pv
c=np.load("/home/alex/noir_ml/results/cmd_fullframe/analysis/cmd_out_ff_joint_sc/cmd_catalogues.npz"); rv,rc=c["rival_m555"],c["rival_colour"]
SC=(.745,.9224); ZP=(24.57534891938532,25.199960712395324); NO=(1000.,1500.); N=64; ky,kx=np.fft.fftfreq(N)[:,None],np.fft.fftfreq(N)[None]
f=lambda b,m:SC[b]*1279*10**(-.4*(m-ZP[b]))
def sig(b,fa):
    p=np.nan_to_num(fits.getdata(M+("psf_m32_v2_centred.fits","psf_m32v_v2_centred.fits")[b]).astype(float)).squeeze(); p/=p.sum(); q=np.zeros((N,N)); q[:31,:31]=p; o=abs(np.fft.fft2(q))**2*((np.hypot(ky,kx)<.26) if b else 1); conf=(f(b,new[new[:,1]>=24.5][:,b])**2).sum()/2048**2+fa; u=(np.hypot(ky,kx)>0)&(o>0); return 1/np.sqrt((o/(NO[b]+conf*o))[u].sum()/N**2)
s=(sig(0,3e4),sig(1,1.03e5)); print("best-case flux error, F435W / F555W, network units:",np.round(s))
P=lambda x:" ".join(f"{q:5.2f}" for q in np.percentile(x,[16,50,84])) if len(x)>20 else "   too few"
print("F555W      colour 16/50/84%: planted | new list | old list | rival's catalogue   S/N F555W alone -> both filters: planted colours | new-list colours")
for lo in np.arange(22,24,.5):
    g=lambda v:(v>=lo)&(v<lo+.5); a,b=pc[g(pv)],(new[:,0]-new[:,1])[g(new[:,1])]; m=lo+.25; sv=f(1,m)/s[1]; two=lambda c:np.median(np.hypot(sv,f(0,m+c)/s[0]))
    print(f"{lo}-{lo+.5}  {P(a)} | {P(b)} | {P((old[:,0]-old[:,1])[g(old[:,1])])} | {P(rc[g(rv)])}    {sv:.1f} -> {two(a):.1f} | {two(b):.1f}   share bluer than 0.3: {np.mean(a<.3):.2f} | {np.mean(b<.3):.2f}   stars {g(old[:,1]).sum()} -> {g(new[:,1]).sum()}")
