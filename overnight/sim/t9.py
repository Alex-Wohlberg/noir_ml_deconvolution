"""Is starfield.OFFSET right? Cross-spectrum phase between the observed bands for OFFSET as set and for zero, against the real frame."""
from score import *
import torch, importlib, gen; from t8 import obs
S=importlib.import_module("new.starfield"); r={b:rd(FILES[b][0]) for b in BANDS}; q=[obs(r["f555w"][i:i+1024,j:j+1024],r["f435w"][i:i+1024,j:j+1024]) for i in (0,1024) for j in (0,1024)]; print("real",np.mean(q,0).round(3),"+-",(np.std(q,0)/2).round(3))
for o in (S.OFFSET,(0.,0.)):
    S.OFFSET=o; q=[]
    for s in (1,2): im,_=gen.field(S,str(HERE/"new/m32_starlist_v2.npy"),400+s); q.append(obs(im["f555w"],im["f435w"]))
    print("OFFSET",o,"sim",np.round(q,3).tolist())
