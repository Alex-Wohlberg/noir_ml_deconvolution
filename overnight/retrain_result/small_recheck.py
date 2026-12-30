"""small_recheck.py   one-pass small networks (sim/cache ab_new_1, ab_new_2; images made by the second agent) against the present 4-run average and the
rival, with the FROZEN scorer's functions. Frames 1-4, reused many times: unplanned check, not a test."""
import sys; sys.path.insert(0,"/home/alex/noir_ml/mycode/overnight/retrain")
import score_retrain as S, numpy as np
W="/tmp/claude-1000/s/196184181618/scratchpad/agent_sky2/"; M0=S.mosaic
def mosaic(arm,s,b):
    if arm[0]!="small": return M0(arm,s,b)
    f=np.load(f"{W}sm_{arm[1]}_{s}.npy")[(S.B,S.V).index(b)].astype(float); o=np.zeros((S.W,S.W))
    for i,j in S.CO: t=f[i:i+128,j:j+128]; o[i:i+128,j:j+128]=t-S.A.sky_stats(t)[0]
    return o
S.mosaic=mosaic; r4=("","_s10","_s11","_s12"); arms=dict(small1=("small","new_1"),small2=("small","new_2"),avg4=("cmd_xb_cross",r4),rival="rival"); F=(1,2,3,4)
T={s:dict(np.load(S.D/f"m32_ast/ast{s}_stars.npz")) for s in F}; cat={(a,s):S.catalogue(arms[a],s) for a in arms for s in (0,*F)}; zp={a:S.zeros(cat,a,F,T) for a in arms}
al=lambda k:np.concatenate([T[s][k] for s in F]); v=al("v"); cell=(al("y")//256).astype(int)*8+(al("x")//256).astype(int); P=(v>=22.5)&(v<24); print({a:np.round(list(z.values()),3).tolist() for a,z in zp.items()},P.sum())
for nm,(how,N) in S.LISTS.items():
    o={a:S.score(cat,a,F,T,zp[a],how,N) for a in arms}; print(nm,"| "+"  ".join(f"{a} {S.comp(o[a],P):.1f}" for a in arms)+" | "+"  ".join(f"{a}-{b} {z[0]:+.1f}+-{z[1]:.1f}" for a,b in (("small1","avg4"),("small2","avg4"),("small1","rival"),("small2","rival"),("avg4","rival")) for z in [S.jack(lambda q:S.comp(o[a],P&q)-S.comp(o[b],P&q),cell)]))
    if nm=="F555W, 7 sigma":
        for lo in (21,22,22.5,23,23.5): m=(v>=lo)&(v<lo+.5); print("   ",lo,"  ".join(f"{a} {np.nanmedian(o[a][2][m]):+.3f} ({S.A.mad(o[a][2][m][np.isfinite(o[a][2][m])]):.3f})" for a in arms))
