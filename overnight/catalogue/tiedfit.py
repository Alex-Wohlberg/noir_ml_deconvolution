"""PSF fitting of all listed stars at once to the OBSERVED frame, each brightness tied to its value in the
deconvolved image with a chosen looseness tau (in units of the isolated-star error). tau=0: image value; tau=inf: free fit.
Star positions are spread on the pixel grid with a small Gaussian which is divided out of the PSF in Fourier space."""
from feats import *
import scipy.sparse as sp, scipy.fft as sf
from s1_resid import bg
NP = 2048; SG = .9; HW = 4; OFF = (-.046, .122)        # F435W minus F555W position, measured on real stars by the second analyst
def splat(x, y):
    ix, iy = np.round(x).astype(int), np.round(y).astype(int); d = np.arange(-HW, HW+1); gx = np.exp(-(ix[:, None]+d-x[:, None])**2/2/SG**2); gy = np.exp(-(iy[:, None]+d-y[:, None])**2/2/SG**2)
    X, Y = (ix[:, None]+d) % NP, (iy[:, None]+d) % NP; val = (gy[:, :, None]*gx[:, None])/(2*np.pi*SG**2); cols = np.repeat(np.arange(len(x)), (2*HW+1)**2)
    return sp.csr_matrix((val.ravel(), ((Y[:, :, None]*NP+X[:, None]).ravel(), cols)), shape=(NP*NP, len(x)))
_u, _v = np.fft.fftfreq(NP)[:, None], np.fft.rfftfreq(NP)[None]; GH = np.exp(-2*np.pi**2*SG**2*(_u**2+_v**2))
def weights(b, obs):
    v0 = (1000 if b == B else 1500)/SA[b]**2; return 1/np.clip(v0+3.75*(uniform_filter(obs, 3)-np.median(obs)), .4*v0, None)
def fit(x, y, f0, s, b, taus, n0, kappa=.3, it=40, kern="avg4", post=1):
    """returns {tau: flux}. n0 = isolated-star flux error per star."""
    if b == B: x, y = x+OFF[0], y+OFF[1]
    obs = observed(s, b); W = weights(b, obs); K = otf(kernel(kern, b)); K2 = np.where(abs(K) > 1e-4, K/GH, 0); S = splat(x, y); St = S.T.tocsr()
    A_ = lambda f: sf.irfft2(sf.rfft2((S@f).reshape(NP, NP))*K2, (NP, NP)); At = lambda r: St@sf.irfft2(sf.rfft2(r)*K2.conj(), (NP, NP)).ravel()
    p2 = (np.fft.irfft2(K, (NP, NP))**2).sum(); dg = p2*W[np.round(y).astype(int) % NP, np.round(x).astype(int) % NP]; out = {}
    for tau in taus:
        D = 1/((tau*n0)**2+(kappa*f0)**2) if np.isfinite(tau) else 1e-6*dg; f = np.clip(f0, 0, None)
        for _ in range(1+post):
            r = obs-A_(f); r -= bg(r, 64); g = At(W*r)-D*(f-f0 if np.isfinite(tau) else 0); M = 1/(dg+D); d = np.zeros_like(f); z = M*g; p = z; rz = g@z
            for _ in range(it):
                q = At(W*A_(p))+D*p; a = rz/(p@q); d += a*p; g = g-a*q; z = M*g; n = g@z; p = z+n/rz*p; rz = n
                if rz < 1e-6*abs(d@(d/M)): break
            f = f+d
        out[tau] = f
    return out
if __name__ == "__main__":
    import time; m = sys.argv[1]; cut = float(sys.argv[2]); S0 = [int(a) for a in sys.argv[3].split(",")]; TA = [float(a) for a in os.environ.get("TAUS", ".3,.6,1,2,inf").split(",")]; KA = float(os.environ.get("KAPPA", .3)); TAG = os.environ.get("TAG", ""); n = noise(); Z = {"avg4": {V: 1., B: 1.}, "rival": {V: 1.09, B: 1.03}}[m]
    for s in S0:
        o = table(m, s); k = o["s"+V] > cut; t = o["t"][k].astype(int); sav = {"k": k}
        for b in BANDS:
            t0 = time.time(); r = fit(o["x"][k].astype(float), o["y"][k].astype(float), (o["s"+b][k]*n[b][t]/Z[b]).astype(float), s, b, TA, n[b][t], KA, kern=m)
            for ta, f in r.items(): sav[f"{b}_{ta}"] = (f/n[b][t]).astype(np.float32)
            print(m, s, b, int(k.sum()), round(time.time()-t0), "s", flush=True)
        np.savez(CACHE/f"fit{TAG}_{m}_{s}_{cut}.npz", **sav)
