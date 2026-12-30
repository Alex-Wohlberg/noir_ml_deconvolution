"""common.py: what development (dev.py), tests and the final look (final.py) share. Fields, lists, matching, chance and errors are variable/score.py's own functions; only a separate `rank` is added to its lists."""
import contextlib, hashlib, importlib.util, os, sys; os.environ.setdefault("OMP_NUM_THREADS", "1"); sys.dont_write_bytecode = True
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent)]
from net import *
import evi
NIGHT = MY/"overnight/2026-12-29_night"; _s = importlib.util.spec_from_file_location("realpsf", NIGHT/"realpsf/realpsf.py"); R = importlib.util.module_from_spec(_s); sys.modules["realpsf"] = R; _s.loader.exec_module(R); VS = R.VS; torch.set_num_threads(1)
V, UNIT = VS.V, VS.UNIT; _m = Batch([nominal()], 64).one[0]; evi.UNITS = np.array([S.SIGMA_DET[b]/float(_m[b]) for b in (0, 1)]); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
def model(q):
    """the told image set (varfield.ImageSet) as evi.Model"""
    return evi.Model(np.stack(q.told), np.array(q.noise)*NV, np.array(q.slope)*NS, q.cut)
def told(q, size=1., m32=False):
    """what a method is told about image set q: its PSF `size` times as wide, or M32's PSF"""
    return ImageSet(q.truth, [m32_psf(b) for b in (0, 1)] if m32 else [warp(p, size) for p in q.truth], q.noise, q.slope, q.cut)
def desky(z, n): z = z.copy(); [z.__setitem__(np.s_[a:a+n, b:b+n], z[a:a+n, b:b+n]-VS.sky_stats(z[a:a+n, b:b+n])[0]) for a in range(0, z.shape[0], n) for b in range(0, z.shape[1], n)]; return z
def peaks(im, block):
    """network image (2, H, W) in counts -> every source: place (pixel index), light in both filters. variable/score.py's `listed` without its cut to the inner field"""
    z = [desky(np.array(q, float), block) for q in im]; k = VS.gaussian_filter(z[V], .7); y, x = np.nonzero((k == VS.maximum_filter(k, 3)) & (k > 0)); q = np.clip(np.pad(z[V], 1), 0, None); W = [(i, j, q[y+1+i, x+1+j]) for i in (-1, 0, 1) for j in (-1, 0, 1)]; T = sum(w for *_, w in W)+1e-9
    p = np.c_[x+sum(j*w for _, j, w in W)/T, y+sum(i*w for i, _, w in W)/T]; f = np.stack([(9*VS.uniform_filter(q, 3))[y, x] for q in z], 1); g = f[:, 1] > 0; return p[g], f[g]
@torch.no_grad()
def netimage(n, o, q, a):
    """light in counts (2, H, W) of network a on observed o (2, H, W), told image set q"""
    N = o.shape[-1]+32; B = Batch([q], N); return (flux(n(*inputs(torch.tensor(o)[None], B)))[0]*B.one[0, :, None, None]).numpy()
def merge(p, f, c, m, q=.7, u=1., E=3.):
    """the network's list as it is, plus the added stars. Rank of an added star = q x S/N x (error of an isolated star's light / error of this star's light)^u, S/N in the told units, so it is on the scale of the network's light.
    Fitted light is brought to the network's own scale with ONE factor, the median of network / fitted light above S/N 10. Network peaks too faint for the fit that lie within 1 px of an added star are the same source and go.
    -> p, light (n, 2) in counts, rank (n, 2) in S/N, added"""
    h = ~c["added"]; s = c["src"][h]; b = (f[s, 1] > 10*m.SD[1]) & (c["f"][h][:, 1] > 0); g = np.median(f[s, 1][b]/c["f"][h][b, 1]) if b.sum() > 20 else 1.; k = c["added"] & (c["E"] > E); P = np.c_[c["x"], c["y"]][k]; L = c["f"][k]*g; r = q*L/m.SD*np.minimum(1, m.alone()/np.maximum(c["sig"][k], 1e-9))**u; e = np.ones(len(p), bool)
    if k.any(): d, _ = VS.cKDTree(P).query(p); e = ~((d < 1) & (f[:, 1] <= evi.OPT["start"]*m.SD[1]))
    return np.r_[p[e], P], np.r_[f[e], L], np.r_[f[e]/m.SD, r], np.r_[np.zeros(e.sum(), bool), np.ones(len(P), bool)]
