"""make_field.py: one new simulated m32 field (1024 px, both filters) with every star known.
Same recipe as the training simulator (overnight/retrain/starfield.py, corrected star list), a seed never used for training:
m32's star counts, sky, noise and PSFs. Network flux units. Truth keeps the sub-pixel positions (pixel centres = integers)."""
import importlib.util, sys
from pathlib import Path
import numpy as np, torch
H = Path(__file__).resolve().parent; M = H.parent; SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 20261227; OUT = H/("cache/tune.npz" if len(sys.argv) > 1 else "cache/field.npz"); P, PAD = 1024, 32
sp = importlib.util.spec_from_file_location("sf2", M/"overnight/retrain/starfield.py"); S = importlib.util.module_from_spec(sp); sp.loader.exec_module(S); S.HERE = M/"overnight/sim/new"
L = S.HERE/"m32_starlist_v2.npy"; torch.set_num_threads(3)
small = S.StarField(stars=L, seed=7); sc = S.StarField.scenes; S.StarField.scenes = lambda self, n, **k: (torch.zeros(1, 2, 4, 4), None, None)
big = S.StarField(stars=L, seed=SEED, patch=P, pad=PAD); S.StarField.scenes = sc; big.ped = small.ped
got = []; sp0 = big._splat; big._splat = lambda i, w, n: (got.append(i.clone()) if n == big.fm**2 else None, sp0(i, w, n))[1]
o, tr, (s, st, mag) = big.scenes(1, plain=True); fi = got[1]; y, x = (fi//big.fm)/4-PAD, (fi % big.fm)/4-PAD       # F555W positions as rendered
k = (x > -.5) & (x < P-.5) & (y > -.5) & (y < P-.5)
sky = [float(S.SKY[b]-big.ped[b]) for b in (0, 1)]
np.savez(OUT, obs=o[0].numpy(), ideal=tr[0].numpy(), x=x[k].numpy(), y=y[k].numpy(), v=mag[k, 1].numpy(), b=mag[k, 0].numpy(), f=st[1][1][k].numpy(), sky=sky)
print("stars", int(k.sum()), "per px2", float(k.sum())/P**2, "sky", sky, "median observed", [float(o[0, b].median()) for b in (0, 1)], "ideal/list flux", float(tr[0, 1].sum()/st[1][1][k].sum()))
f = np.load(OUT); zp = f["v"]+2.5*np.log10(f["f"]); print("zero point", zp.min(), zp.max())
