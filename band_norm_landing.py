#!/usr/bin/env python3
"""Where does F435W data LAND in each prior's input range?

`--split-norms` keeps the physical flux correct and re-encodes it with the
CHECKPOINT's asinh constants. Those constants differ a lot between the bands:

    ideal   beta 247.3 span 7.383   (F435W)
            beta 945.5 span 8.536   (F555W)

so the same physical flux maps to a different z depending on whose prior you
hand it to. A prior only ever learned p(ideal|observed) over the z-range its own
data occupied; anything that lands outside that range is extrapolation, and the
direction of the shift predicts the direction of the failure.

This prints, for the actual F435W val sources, the z they occupy under each
checkpoint's norm, against the z-range each prior was TRAINED on.
"""
import json
import numpy as np
import torch

from red_pnp_deconvolve import TorchNorm

ML = "/home/alex/noir_ml/global/ml-decon"
CK = {
    "F435W prior": f"{ML}/m32sim_arms/ckpt_m32sim_f435w_wide/dataset_norm.json",
    "F555W prior": f"{ML}/m32sim_arms/ckpt_m32sim_f555w_wide/dataset_norm.json",
}
DATA = f"{ML}/data/m32_sim_f435w_p128"

norms = {k: json.load(open(v)) for k, v in CK.items()}
dn = json.load(open(f"{DATA}/norm.json"))

# --- the F435W val sources, in physical flux ---------------------------------
zi = np.load(f"{DATA}/val_ideal.npy", mmap_mode="r")[:64, 0]
tru = TorchNorm(dn["ideal"]).inverse(torch.from_numpy(np.asarray(zi))).numpy()
src = tru[tru > 0]
qs = [50, 90, 99, 99.9]
fl = np.percentile(src, qs)

W = 76
print("=" * W)
print("WHERE F435W FLUX LANDS IN EACH PRIOR'S RANGE  (ideal channel)")
print("=" * W)
print(f"\n  {'F435W source flux':>22s}" +
      "".join(f"{k:>16s}" for k in CK))
for q, f in zip(qs, fl):
    zs = [float(TorchNorm(n["ideal"]).forward(torch.tensor(f))) for n in norms.values()]
    print(f"  p{q:<5g} {f:14.1f}" + "".join(f"{z:16.4f}" for z in zs))

print("\n  ... against the z-range each prior was TRAINED on (its own ideal):")
for name, d in [("F435W prior", f"{ML}/data/m32_sim_f435w_p128"),
                ("F555W prior", f"{ML}/data/m32_sim_f555w_p128")]:
    z = np.asarray(np.load(f"{d}/train_ideal.npy", mmap_mode="r")[:64, 0], np.float64)
    nz = z[z > 0]
    print(f"    {name}: trained ideal z  p50 {np.percentile(nz, 50):.4f}"
          f"  p90 {np.percentile(nz, 90):.4f}"
          f"  p99 {np.percentile(nz, 99):.4f}"
          f"  p99.9 {np.percentile(nz, 99.9):.4f}")

# --- same story on the conditioning channel ----------------------------------
print("\n" + "=" * W)
print("SAME, CONDITIONING CHANNEL (observed) -- this is what sets the threshold")
print("=" * W)
zo = np.load(f"{DATA}/val_observed.npy", mmap_mode="r")[:64, 0]
obs = TorchNorm(dn["observed"]).inverse(torch.from_numpy(np.asarray(zo))).numpy()
print(f"\n  {'F435W observed flux':>22s}" + "".join(f"{k:>16s}" for k in CK))
for q in (1, 50, 99, 99.9):
    f = float(np.percentile(obs, q))
    zs = [float(TorchNorm(n["observed"]).forward(torch.tensor(f))) for n in norms.values()]
    print(f"  p{q:<5g} {f:14.1f}" + "".join(f"{z:16.4f}" for z in zs))

for name, d in [("F435W prior", f"{ML}/data/m32_sim_f435w_p128"),
                ("F555W prior", f"{ML}/data/m32_sim_f555w_p128")]:
    z = np.asarray(np.load(f"{d}/train_observed.npy", mmap_mode="r")[:64, 0], np.float64)
    print(f"    {name}: trained observed z  p1 {np.percentile(z, 1):.4f}"
          f"  p50 {np.percentile(z, 50):.4f}"
          f"  p99 {np.percentile(z, 99):.4f}"
          f"  p99.9 {np.percentile(z, 99.9):.4f}")

# --- the one-number summary --------------------------------------------------
print("\n" + "=" * W)
print("THE SHIFT, AS A FRACTION OF EACH PRIOR'S OWN DYNAMIC RANGE")
print("=" * W)
for ch, arr, dnk in (("ideal", src, "ideal"), ("observed", obs.ravel(), "observed")):
    f99 = float(np.percentile(arr, 99))
    z_own = float(TorchNorm(norms["F435W prior"][dnk]).forward(torch.tensor(f99)))
    z_oth = float(TorchNorm(norms["F555W prior"][dnk]).forward(torch.tensor(f99)))
    print(f"  {ch:9s} p99 flux {f99:9.1f} ->  own norm z {z_own:.4f}"
          f"   f555w norm z {z_oth:.4f}   ratio {z_oth / z_own:.3f}")
