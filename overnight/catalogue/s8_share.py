"""Brightness by sharing the light of the deconvolved image among neighbouring stars (each a small Gaussian), instead of a 3x3 box."""
from feats import *
import scipy.sparse as sp
T = truth(DEV); S0 = (0,)+DEV; CFG = (("V", 1), ("both", 1), ("V", 2), ("both", 2))
def share(o, m, s, sg, it, hw=3, cut=.3):
    k = o["h"] > cut; x, y = o["x"][k].astype(float), o["y"][k].astype(float); out = {}
    for b in BANDS:
        xx, yy = (x-.046, y+.122) if b == B else (x, y); ix, iy = np.round(xx).astype(int), np.round(yy).astype(int); d = np.arange(-hw, hw+1); gx = np.exp(-(ix[:, None]+d-xx[:, None])**2/2/sg**2); gy = np.exp(-(iy[:, None]+d-yy[:, None])**2/2/sg**2); g = gy[:, :, None]*gx[:, None]; g /= g.sum((1, 2), keepdims=True)
        Y, X_ = np.clip(iy[:, None]+d, 0, 2047), np.clip(ix[:, None]+d, 0, 2047); S = sp.csr_matrix((g.ravel(), ((Y[:, :, None]*2048+X_[:, None]).ravel(), np.repeat(np.arange(len(x)), (2*hw+1)**2))), shape=(2048**2, len(x))); St = S.T.tocsr()
        im = np.clip(image(m, s, b), 0, None).ravel().astype(float); f = np.clip(o["s"+b][k]*noise()[b][o["t"][k].astype(int)], 50, None).astype(float); sky = 2.
        for _ in range(it): f = f*(St@(im/(S@f+sky)))
        r = np.full(len(k), 0.); r[k] = f/noise()[b][o["t"][k].astype(int)]; out[b] = r
    return out
if __name__ == "__main__":
    for m in ("avg4", "rival"):
        tab = {s: table(m, s) for s in S0}; ref = {"cats": {s: cat(tab[s]) for s in S0}}
        for sg in (.5, .7, .9, 1.1):
            for it in (8,):
                q = {s: share(tab[s], m, s, sg, it) for s in S0}; line(f"{m} share sg={sg} it={it}", {s: cat(tab[s], q[s][V], q[s][B], q[s][V], q[s][B]) for s in S0}, ref, T, CFG); line(f"   ranked by box, share for mags", {s: cat(tab[s], None, None, q[s][V], q[s][B]) for s in S0}, ref, T, CFG)
