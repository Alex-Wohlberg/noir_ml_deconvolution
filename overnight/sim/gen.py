"""gen.py TAG STARFIELD_MODULE STARLIST SEEDS [plant]   simulate 1024 px fields (raw counts), run the rival's method, detect, save cache/TAG_SEED.npz
SKYBUG=1 keeps the network-unit sky instead of the real frames' raw level (what the earlier scripts did)."""
from simlib import *
import torch, importlib, time; torch.set_num_threads(1)
P = 1024; PAD = 32
def field(S, lst, seed, P=P, PAD=PAD):
    small = S.StarField(stars=lst, seed=7); sc = S.StarField.scenes; S.StarField.scenes = lambda self, n, **k: (torch.zeros(1, 2, 4, 4), None, None)
    try: big = S.StarField(stars=lst, seed=1000+seed, patch=P, pad=PAD)
    finally: S.StarField.scenes = sc
    big.ped = small.ped; o, tr, (s, st, mag) = big.scenes(1, plain=True); t = []
    px, _ = st[1]; k = ((px >= PAD) & (px < PAD+P)).all(1); return {b: to_raw(o[0, i].numpy(), b) for i, b in enumerate(BANDS)}, np.c_[(px[k]-PAD).numpy(), mag[k].numpy()]
def render(shape, band, x, y, f):
    from ast_make import stamp
    p, cy, cx = stamp(band); im = np.zeros((shape[0]+128, shape[1]+128)); F = np.fft.fft2(p); u, v = np.fft.fftfreq(p.shape[0])[:, None], np.fft.fftfreq(p.shape[1])[None]
    for a, b, g in zip(x, y, f):
        i, j = int(round(b)), int(round(a)); q = np.fft.ifft2(F*np.exp(-2j*np.pi*(u*(b-i)+v*(a-j)))).real
        im[64+i-cy:64+i-cy+q.shape[0], 64+j-cx:64+j-cx+q.shape[1]] += g*q
    return im[64:-64, 64:-64]
def plant(im, seed):
    """Test stars exactly as ast_make.py: 40 px grid, +-8 px, same magnitudes, colours and photon noise."""
    from ast_make import colours
    rng = np.random.default_rng(5000+seed); g = np.arange(24, P-24, 40)+0.; gy, gx = np.meshgrid(g, g, indexing="ij"); y, x = [(a+rng.uniform(-8, 8, a.shape)).ravel() for a in (gy, gx)]
    v = np.where(rng.random(len(x)) < 1/7, rng.uniform(21, 22, len(x)), rng.uniform(22, 25, len(x))); b = v+colours(v, rng); out = {}
    for band, m in (("f435w", b), ("f555w", v)):
        s = render((P, P), band, x, y, 10**(-.4*(m-ZP[band]))); z = rng.standard_normal(s.shape)*np.sqrt(3.75*np.maximum(s, 0))
        if band == "f555w": z = np.fft.ifft2(np.fft.fft2(z)*(np.hypot(np.fft.fftfreq(P)[:, None], np.fft.fftfreq(P)[None]) < .26)).real
        out[band] = im[band]+s+z
    return out, np.c_[x, y, v, b]
def both(im):
    r = {b: rival(im[b], b) for b in BANDS}; return dict(v=detect(r["f555w"], r["f435w"]), b=detect(r["f435w"], r["f555w"])), r
if __name__ == "__main__":
    tag, mod, lst, seeds = sys.argv[1:5]; sys.path.insert(0, str(HERE)); S = importlib.import_module(mod); pl = "plant" in sys.argv[5:]
    if os.environ.get("FAINT"): S.FAINT = tuple(float(q) for q in os.environ["FAINT"].split(","))
    for seed in (int(q) for q in seeds.split(",")):
        if (CACHE/f"{tag}_{seed}.npz").exists(): continue
        t0 = time.time(); im, tr = field(S, lst, seed)
        if os.environ.get("SKYBUG"): im = {b: im[b]-MED[b]+TGT[b]/A[b] for b in BANDS}
        c, r = both(im); sv = dict(truth=tr.astype(np.float32), v=c["v"], b=c["b"], **{"o_"+b: im[b].astype(np.float32) for b in BANDS})
        if pl: im2, ts = plant(im, seed); c2, _ = both(im2); sv.update(pv=c2["v"], pb=c2["b"], ptruth=ts)
        np.savez(CACHE/f"tmp_{tag}_{seed}.npz", **sv); os.replace(CACHE/f"tmp_{tag}_{seed}.npz", CACHE/f"{tag}_{seed}.npz"); print(tag, seed, f"{time.time()-t0:.0f}s", flush=True)
