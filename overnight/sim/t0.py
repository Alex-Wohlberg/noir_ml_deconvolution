from simlib import *
import time
im=rd(FILES["f435w"][0]).astype(np.float32); print(np.median(im), im.min())
c=im[:1024,:1024]; t=time.time(); x=rival(c,"f435w"); print("rl 160 its 1024", time.time()-t)
r=np.load(CODE/"rl_out/rl_f435w.npy"); q=np.s_[64:-64,64:-64]; print("vs cached full frame resid",np.linalg.norm((x-r[:1024,:1024])[q])/np.linalg.norm(r[:1024,:1024][q]))
for b in BANDS:
    r=np.load(CODE/f"rl_out/rl_{b}.npy"); d=detect(r); h=half(d[:,0],d[:,1]); print(b,"sky of rival",np.median(r))
    for k in CUTS: s=d[:,2]>k*SIG[b]; print(k,s.sum(),(s&(h==0)).sum(),(s&(h==1)).sum(), "4x4 grid", (np.histogram2d(d[s,1],d[s,0],bins=4,range=[[0,2048]]*2)[0]/s.sum()*16).round(2).tolist() if k in(30,10,5) else "")
