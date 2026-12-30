"""Is OFFSET right? A: the two PSF files (which copies agree, where their light sits). B: real frame, bright isolated stars fitted
with each filter's own PSF: does the star sit at the same place in both? C: the same on the saved deconvolved images. Real frame read only."""
import sys, os; sys.path.insert(0, "/home/alex/noir_ml/mycode"); os.chdir("/home/alex/noir_ml/mycode")
import numpy as np
from scipy.ndimage import maximum_filter, median_filter, uniform_filter
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from rl_rival import FILES, rd
P = {}
for b in ("f435w", "f555w"):
    raw, cen = np.nan_to_num(rd(FILES[b][2])), np.nan_to_num(rd(FILES[b][3])); h = cen.shape[0]//2; cy, cx = np.unravel_index(raw.argmax(), raw.shape); r2 = raw[cy-h:cy+h+1, cx-h:cx+h+1]; y, x = np.indices(cen.shape)-h; m = np.hypot(x, y) < 6
    print(b, "31 px file is the raw stamp cut round its peak:", np.allclose(r2/r2.sum(), cen/cen.sum(), rtol=1e-4, atol=1e-7), " centroid inside 6 px (x, y)", round(float((x*cen)[m].sum()/cen[m].sum()), 3), round(float((y*cen)[m].sum()/cen[m].sum()), 3), "peak at centre", np.unravel_index(cen.argmax(), cen.shape) == (h, h)); P[b] = cen/cen.sum()
def fit(im, b, y, x, r=3):
    p = P[b]; n = p.shape[0]; h = n//2; F = np.fft.fft2(p); u, v = np.fft.fftfreq(n)[:, None], np.fft.fftfreq(n)[None]; g = im[y-r:y+r+1, x-r:x+r+1]
    def res(q): s = np.fft.ifft2(F*np.exp(-2j*np.pi*(u*q[1]+v*q[0]))).real[h-r:h+r+1, h-r:h+r+1]; A = np.c_[s.ravel(), np.ones(s.size)]; c = np.linalg.lstsq(A, g.ravel(), rcond=None)[0]; return (A@c-g.ravel())/g.max()
    s = least_squares(res, [0, 0]); return s.x, np.sqrt(np.mean(s.fun**2))
B, V = [rd(FILES[b][0])[:2048, :2048] for b in ("f435w", "f555w")]
pk = (V == maximum_filter(V, 11)) & (V > np.percentile(V, 99.3)); pk[:20] = pk[-20:] = False; pk[:, :20] = pk[:, -20:] = False; ys, xs = np.nonzero(pk); D = []
for y, x in zip(ys, xs):
    (a, ra), (c, rc) = fit(B, "f435w", y, x), fit(V, "f555w", y, x)
    if max(ra, rc) < .05 and abs(a).max() < 1.2 and abs(c).max() < 1.2: D.append(np.r_[a-c, x, y])
D = np.array(D); s = lambda q: (np.median(q[:, :2], 0).round(3), (1.2533*1.4826*np.median(abs(q[:, :2]-np.median(q[:, :2], 0)), 0)/len(q)**.5).round(3), len(q))
print("\nreal frame, F435W minus F555W position (x, y) after fitting each filter's own PSF: median, error, n", *s(D)); [print("   ", l, *s(D[k])) for l, k in (("left", D[:, 2] < 1024), ("right", D[:, 2] >= 1024), ("top", D[:, 3] < 1024), ("bottom", D[:, 3] >= 1024))]
import json
from rl_rival import D as DD
R = "/home/alex/noir_ml/results/cmd_fullframe/"; CO = json.loads((DD/"m32_fullj_sc_f555w/meta.json").read_text())["corners"]
def whole(d, b): t = np.load(R+f"{d}/{b}/val_recon.npy").reshape(-1, 128, 128); o = np.zeros((2048, 2048)); [o.__setitem__((slice(i, i+128), slice(j, j+128)), q) for q, (i, j) in zip(t, CO)]; return o
def cenp(im, y, x): S = np.clip(np.stack([im[y+a, x+c] for a in (-1, 0, 1) for c in (-1, 0, 1)]), 0, None); a = np.repeat([-1, 0, 1], 3)[:, None]; c = np.tile([-1, 0, 1], 3)[:, None]; return np.c_[x+(S*c).sum(0)/S.sum(0), y+(S*a).sum(0)/S.sum(0)]
print("\ndeconvolved images, bright peaks, F435W minus F555W centre (3x3 light), mean, error, n:")
for nm in ("cmd_xb_cross_avg4", "cmd_xb_solo", "cmd_bands_full_joint_sc", "rival method"):
    b, v = [np.load(f"rl_out/rl_{q}.npy").astype(float) if nm == "rival method" else whole(nm, q) for q in ("f435w", "f555w")]; q = []
    for im, t in ((b, 99.7), (v, 99.7)): m = (im == maximum_filter(im, 5)) & (im > np.percentile(im, t)); m[:4] = m[-4:] = False; m[:, :4] = m[:, -4:] = False; q.append(cenp(im, *np.nonzero(m)))
    d, j = cKDTree(q[0]).query(q[1]); k = d < 1.5; e = q[0][j[k]]-q[1][k]; print(f"  {nm:24s}", e.mean(0).round(3), (e.std(0)/k.sum()**.5).round(3), k.sum())
