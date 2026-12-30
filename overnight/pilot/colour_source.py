"""Which F435W is best for faint colours? Light error per planted star (no detection cut), in units of a typical star, 5x5 box and after removing each arm's own gain."""
import numpy as np, pilot_score as Q, ast_score as A
from rl_rival import D
T={s:dict(np.load(D/f"m32_ast/ast{s}_stars.npz")) for s in (1,2,3,4)}
R={(a,s):Q.light((a,s,"f435w",3)) for a in ("cross","avg4","solo","rival") for s in T}
ph={"f435w":R["cross",1][3],"f555w":R["cross",1][3]}
ph["f555w"]=__import__("json").loads((D/"m32_fullj_sc_f555w/meta.json").read_text())["photometry"]
v=np.concatenate([T[s]["v"] for s in T]); ty=np.concatenate([Q.typical(T[s],ph)[0] for s in T]); k=np.concatenate([T[s]["fb"] for s in T])/ty
for lo in (22,22.5,23,23.5):
    g=(v>=lo)&(v<lo+.5); line=f"{lo}-{lo+.5} n{g.sum()}  true spread {A.mad(k[g]):.2f} |"
    for a in ("cross","avg4","solo","rival"):
        y=(np.concatenate([R[a,s][0] for s in T])/ty)[g]; y=y/np.median(y/k[g]); line+=f"  {a}: scatter {A.mad(y-k[g]):.2f}, corr with truth {np.corrcoef(np.argsort(np.argsort(y)),np.argsort(np.argsort(k[g])))[0,1]:+.2f}"
    print(line,flush=True)
