"""run_sim.py TAG "dict of options" [field.npz tag]   Method E on the simulated field (or its first cells), 1 or 2 processes. Saves work/cat_TAG.npz"""
import sys, time, numpy as np, evidence as V, simscore as Z
from multiprocessing import get_context
tag, o = sys.argv[1], eval(sys.argv[2]); fld = sys.argv[3] if len(sys.argv) > 3 else "field"; sub = o.pop("sub", None); np_ = o.pop("procs", 2); lvl = o.pop("lvl", 1)
F = np.load(V.MY/f"paper_benchmark/cache/{fld}.npz"); f = Z.W/f"desk_{fld}.npy"
if not f.exists(): g = Z.setup(f"paper_benchmark/cache/{fld}.npz"); np.save(f, Z.dsk(g, Z.netimage(g, fld)).astype(np.float32))
net = np.load(f).astype(float); obs = F["obs"].astype(np.float32); cells = V.grid(1024, 1024, {**V.OPT, **o}); cells = cells[600:600+sub] if sub else cells; t = time.time()
if np_ == 1: c = V.catalogue(obs, net, o, cells=cells)
else:
    import threading
    def pool(parts):
        with get_context("fork").Pool(np_) as p: return p.map(V._part, parts, chunksize=1)
    c = V.catalogue(obs, net, o, cells=cells, pool=pool)
np.savez(Z.W/f"cat_{tag}.npz", **c); print(tag, o, f"{len(cells)} patches, {time.time()-t:.0f} s, stars {len(c['x'])}, added {c['added'].sum()}", flush=True)
