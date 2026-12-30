"""My own recomputation of the solver agent's main numbers (not its scoring code): run-to-run scatter and bias, short solve against full solve, at the rival's star positions."""
import json, numpy as np
from scipy.ndimage import maximum_filter
D='/home/alex/noir_ml/global/ml-decon/data/'; R='/home/alex/noir_ml/results/cmd_fullframe/cmd_bands_full_joint_sc_ast2'
T=[0,11,33,96,103,143,170,221]; mad=lambda a:1.4826*np.median(np.abs(a-np.median(a)))
def box(im,y,x):
    s=np.median(im); return sum(im[y+i,x+j] for i in(-1,0,1) for j in(-1,0,1))-9*s
for b,pre in(('f555w','cV'),('f435w','cB')):
    M=json.load(open(D+f'm32_fullj_sc_{b}/meta.json')); a=M['normalization']['scale_a']; P=M['photometry']; C=np.array(M['corners'])[T]
    rv=np.load(f'/home/alex/noir_ml/mycode/rl_out/ast2_{b}.npy')*a
    full=np.array([np.load(f'{R}{s}/{b}/val_recon.npy',mmap_mode='r')[T][:,0] for s in('','_s10','_s11','_s12')]).astype(float)
    arms={'full':full}
    for n,f in(('q25',f'{pre}_s25_4'),('q25p',f'{pre}_pair'),('s89',f'{pre}_s80')):
        z=np.load(f'solver/cache/res/{f}.npz'); k=[q for q in z.files if z[q].ndim>=4 and z[q].shape[-1]==128]
        if n=='q25': print(b,{q:z[q].shape for q in z.files})
        k='final' if 'final' in k else ('r' if 'r' in k else k[0]); arms[n]=z[k].astype(float).reshape(-1,8,128,128)
    m=[];F={n:[] for n in arms}
    for t,(i,j) in enumerate(C):
        im=rv[i:i+128,j:j+128]; pk=(im==maximum_filter(im,3)); pk[:5]=pk[-5:]=0; pk[:,:5]=pk[:,-5:]=0; y,x=np.nonzero(pk); f=box(im,y,x); q=f>0; y,x,f=y[q],x[q],f[q]
        m+=list(-2.5*np.log10(f/a/P['exptime'])+P['stmag_zp'])
        for n in arms: F[n].append(np.array([box(r[t],y,x) for r in arms[n]]))
    m=np.array(m); F={n:np.concatenate(v,1) for n,v in F.items()}; ref=F['full'].mean(0)
    for n,f in F.items():
        mag=-2.5*np.log10(np.clip(f,ref*.05,None)/ref); o=[]
        for lo,hi in((21,22),(22,22.5),(22.5,23),(23,23.5),(23.5,24),(23,24)):
            q=(m>=lo)&(m<hi)&(ref>0); d=[mad((mag[i]-mag[j])[q])/2**.5 for i in range(len(f)) for j in range(i)]
            o.append(f"{lo}: scatter {np.mean(d) if d else np.nan:.3f} bias {np.median(-2.5*np.log10(np.clip(f.mean(0),ref*.05,None)/ref)[q]):+.3f}")
        print(b,n,len(f),'runs |',' | '.join(o))
