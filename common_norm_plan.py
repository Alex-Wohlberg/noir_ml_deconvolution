#!/usr/bin/env python3
"""What a COMMON asinh map would do to the two bands -- the numbers behind step 1.

The claim under test is uncomfortable: because `beta_ideal` is fit per band as
the median non-zero truth pixel, and that tracks how bright that band's stars
are, the per-band normalisation DIVIDES OUT THE COLOUR. Two datasets of the same
stars end up occupying the same z range even though one is ~4x brighter in
counts -- and colour is the only thing the CMD measures.

Prints the same source population under (a) each band's own fitted norm and
(b) one common (median, beta, span) over both, so the size of the effect is
visible rather than asserted.
"""
import json
import numpy as np
import torch

from red_pnp_deconvolve import TorchNorm

ML = "/home/alex/noir_ml/global/ml-decon"
D = {"F435W": f"{ML}/data/m32_sim_f435w_p128",
     "F555W": f"{ML}/data/m32_sim_f555w_p128"}
QS = [50, 90, 99, 99.9]

flux, own = {}, {}
for band, d in D.items():
    n = json.load(open(f"{d}/norm.json"))
    z = np.load(f"{d}/train_ideal.npy", mmap_mode="r")[:256, 0]
    x = TorchNorm(n["ideal"]).inverse(torch.from_numpy(np.asarray(z))).numpy()
    flux[band] = x[x > 0]
    own[band] = n["ideal"]

W = 74
print("=" * W)
print("STEP 1 -- DOES THE PER-BAND asinh DIVIDE OUT THE COLOUR?")
print("=" * W)
print(f"\n  {'':8s}" + "".join(f"{'p%g' % q:>12s}" for q in QS))
for band in D:
    print(f"  {band} flux" + "".join(f"{v:12.1f}" for v in np.percentile(flux[band], QS)))
r = np.percentile(flux["F555W"], QS) / np.percentile(flux["F435W"], QS)
print(f"  {'V/B':8s}" + "".join(f"{v:12.2f}" for v in r)
      + "   <- the real colour, in flux")

print("\n  the SAME sources, each through its OWN band's fitted norm:")
for band in D:
    z = [float(TorchNorm(own[band]).forward(torch.tensor(f)))
         for f in np.percentile(flux[band], QS)]
    print(f"  {band} z   " + "".join(f"{v:12.4f}" for v in z))
zb = np.array([float(TorchNorm(own["F435W"]).forward(torch.tensor(f)))
               for f in np.percentile(flux["F435W"], QS)])
zv = np.array([float(TorchNorm(own["F555W"]).forward(torch.tensor(f)))
               for f in np.percentile(flux["F555W"], QS)])
print(f"  {'V/B':8s}" + "".join(f"{v:12.2f}" for v in zv / zb)
      + "   <- what the networks see")
print(f"\n  A {r[0]:.1f}x flux difference arrives at the two networks as "
      f"{zv[0] / zb[0]:.2f}x in z.")
print("  Each prior is trained on a population that looks identical in its own")
print("  units, so neither can carry the colour -- the norm already spent it.")

# ---- the common map --------------------------------------------------------
both = np.concatenate([flux["F435W"], flux["F555W"]])
beta_c = float(np.median(both))
hi_c = float(np.arcsinh(max(flux["F435W"].max(), flux["F555W"].max()) / beta_c))
common = {"method": "asinh", "median": 0.0, "beta": beta_c,
          "lo_s": 0.0, "hi_s": hi_c}
print("\n" + "=" * W)
print("THE COMMON IDEAL MAP TO PIN  (median 0, both bands' non-zero pixels)")
print("=" * W)
print(f"  ideal_asinh_beta : {beta_c:.4f}      (per-band fits were "
      f"{own['F435W']['beta']:.1f} and {own['F555W']['beta']:.1f})")
print(f"  lo_s / hi_s      : 0.0 / {hi_c:.6f}  (per-band spans were "
      f"{own['F435W']['hi_s']:.3f} and {own['F555W']['hi_s']:.3f})")
print(f"\n  {'':8s}" + "".join(f"{'p%g' % q:>12s}" for q in QS))
for band in D:
    z = [float(TorchNorm(common).forward(torch.tensor(f)))
         for f in np.percentile(flux[band], QS)]
    print(f"  {band} z   " + "".join(f"{v:12.4f}" for v in z))
zb2 = np.array([float(TorchNorm(common).forward(torch.tensor(f)))
                for f in np.percentile(flux["F435W"], QS)])
zv2 = np.array([float(TorchNorm(common).forward(torch.tensor(f)))
                for f in np.percentile(flux["F555W"], QS)])
print(f"  {'V/B':8s}" + "".join(f"{v:12.2f}" for v in zv2 / zb2)
      + "   <- colour now SURVIVES into z")
print(f"\n  Cost to watch: F435W's median source moves "
      f"{zb[0]:.4f} -> {zb2[0]:.4f} "
      f"({zb2[0] / zb[0]:.2f}x), i.e. the B prior must now work lower in its")
print("  range. That is correct -- B really is the fainter band -- but it is")
print("  only safe if the prior is TRAINED on both bands under this map.")
