"""One long-lived process: runs queue/*.py snippets in name order (so only one job uses the CPU)."""
from solve_lib import *
import glob, os, shutil, traceback
net, ck = network()
SMALL = '/home/alex/noir_ml/global/ml-decon/m32sim_arms/ckpt_m32sim_f555w_small/best.pt'
def job(name, groups, band, sched, seeds, fn=net, **kw):
    """solve every tile of every group with every seed; save cache/res/<name>.npz"""
    out = HERE/f'cache/res/{name}.npz'
    if out.exists(): print(name, 'exists'); return
    s = time.time(); n = len(seeds); ims = {}; snaps = {}; init = kw.pop('init', None)
    for f, tiles in groups:
        dat = data(kw.get('ckd') or ck, f, band, tiles); rep = lambda a: a.repeat(n, 1, 1, 1)
        d = (rep(dat[0]), rep(dat[1]), rep(dat[2]), dat[3]); sd = [1000*q+t for q in seeds for t in tiles]; kk = {a: v for a, v in kw.items() if a != 'ckd'}
        r, S, c = solve(fn, d, band, sched, sd, z0=None if init is None else init[f], ckpt=HERE/f'cache/ck_{name}{f}.pt', **kk)
        ims[f] = r.reshape(n, len(tiles), 128, 128).astype(np.float32)
        for k, v in S.items(): snaps[f'{f}@{k}'] = v.reshape(n, len(tiles), 128, 128)
    np.savez(str(out)[:-4]+'.part.npz', calls=c, sched=np.array([(a, b, len(g)) for a, b, g in sched]), **ims, **snaps)
    Path(str(out)[:-4]+'.part.npz').replace(out)
    [p.unlink() for p in (HERE/'cache').glob(f'ck_{name}_ast*.pt')]   # own checkpoints only
    print(f'{name}: {c} calls per tile, {sum(len(t) for _, t in groups)*n} tile-runs, {time.time()-s:.0f}s = {(time.time()-s)/c/n/sum(len(t) for _, t in groups):.2f} s/call', flush=True)
def cum(sched): return np.cumsum([len(g) for _, _, g in sched])
if __name__ == '__main__':
    while not (HERE/'queue/STOP').exists():
        q = sorted(glob.glob(str(HERE/'queue/*.py')))
        if not q: time.sleep(5); continue
        print('#', Path(q[0]).name, time.strftime('%T'), flush=True)
        try: exec(open(q[0]).read(), dict(globals()))
        except Exception: traceback.print_exc()
        shutil.move(q[0], HERE/'done'/Path(q[0]).name)
