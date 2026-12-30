import sys; sys.path.insert(0,"/home/alex/noir_ml/mycode/overnight/retrain")
import score_retrain as S, numpy as np
B={"f435w","f555w"}; orig=S.np.load
# arms given as list of (base,run): patch mosaic to average mixed runs
def mosaic(arm,s,b):
    if arm=="rival": return M0(arm,s,b)
    T=0
    for base,r in arm: T=T+np.load(S.A.R/f"{base}{'_ast'+str(s) if s else ''}{r}/{b}/val_recon.npy").reshape(-1,128,128).astype(float)/len(arm)
    T=T/S.MT[b]["normalization"]["scale_a"]; o=np.zeros((S.W,S.W))
    for t,(i,j) in zip(T,S.CO): o[i:i+128,j:j+128]=t-S.A.sky_stats(t)[0]
    return o
M0=S.mosaic; S.mosaic=mosaic; n,x="cmd_sky2_cross","cmd_xb_cross"
arms=dict(old=((x,"_s10"),(x,"_s11")),new=((n,"_s10"),(n,"_s11")),mixA=((n,"_s10"),(x,"_s11")),mixB=((n,"_s11"),(x,"_s10")),all4=((n,"_s10"),(n,"_s11"),(x,"_s10"),(x,"_s11")),rival="rival")
F=(101,102,103,104) if sys.argv[1]=="a" else (105,106,107,108)
T={s:dict(np.load(S.D/f"m32_ast/ast{s}_stars.npz")) for s in F}; cat={(a,s):S.catalogue(arms[a],s) for a in arms for s in (0,*F)}; zp={a:S.zeros(cat,a,F,T) for a in arms}
al=lambda k:np.concatenate([T[s][k] for s in F]); v=al("v"); cell=(al("y")//256).astype(int)*8+(al("x")//256).astype(int); P=(v>=22.5)&(v<24)
for nm,(how,N) in S.LISTS.items():
    o={a:S.score(cat,a,F,T,zp[a],how,N) for a in arms}; print(sys.argv[1],nm,"| "+"  ".join(f"{a}-{b} {z[0]:+.1f}+-{z[1]:.1f}" for a,b in (("mixA","old"),("mixB","old"),("mixA","new"),("mixB","new"),("all4","old"),("all4","rival")) for z in [S.jack(lambda q:S.comp(o[a],P&q)-S.comp(o[b],P&q),cell)]))
