"""d_more.py run|show   test d again with 24 instead of 8 simulated fields of the final recipe (fields 200-223), all pooled; decided after 8 fields left the scatter test limited by its own noise."""
from score import *
import subprocess
if "run" in sys.argv:
    P=[subprocess.Popen([sys.executable,str(HERE/"gen.py"),"final_new","new.starfield",str(HERE/"new/m32_starlist_v2.npy"),",".join(map(str,range(208+i,224,2))),"plant"]) for i in (0,1)]; [p.wait() for p in P]
R=real_ast(); Q=[(R[f"v{s}"],R["v"],R[f"t{s}"]) for s in (1,2,3,4)]
def get(tag,ss): return [(c["pv"],c["v"],c["ptruth"]) for c in (np.load(CACHE/f"final_{tag}_{s}.npz") for s in ss)]
for name,P in (("old sky, 8 fields",get("old",range(100,108))),("new sky, final, 24 fields",get("new",range(200,224))),("new sky, first look (F555W sky 4% low), 8 fields",get("new",range(100,108)))):
    print("\n"+name)
    for cut in (7,5):
        r,s=ast_table(Q,cut),ast_table(P,cut)
        for a,b in zip(r[1:5],s[1:5]): rc,rs=a[2]/b[2],a[4]/b[4]; print(f"  {cut} sigma {a[0]:.1f}-{a[0]+.5:.1f}: completeness {a[2]:.3f} / {b[2]:.3f} = {rc:.2f}+-{rc*np.hypot(a[3]/a[2],b[3]/b[2]):.2f}{'' if abs(rc-1)<=.1 else ' *'}   scatter {a[4]:.3f} / {b[4]:.3f} = {rs:.2f}+-{rs*np.hypot(a[5]/a[4],b[5]/b[4]):.2f}{'' if abs(rs-1)<=.1 else ' *'}   bias {a[6]:+.2f} / {b[6]:+.2f}   (n {a[1]:.0f} / {b[1]:.0f})")
