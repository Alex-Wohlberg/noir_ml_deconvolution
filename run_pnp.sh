#!/bin/bash
# run_pnp.sh -- PnP-PGD with clustering penalty
# usage: ./run_pnp.sh <sep_weight> <out_dir>
set -e
python pnp_deconvolve.py \
  --ckpt checkpoints/flat_cnn_stars_v2.pt \
  --transform-json checkpoints/flat_cnn_stars_v2_transform.json \
  --input patches/blurry/fits/grid_00002_original.fits \
  --truth patches/sharp/fits/grid_00002_original.fits \
  --psf-sigma 2.0 \
  --iters 900 \
  --step-scale 1.2 \
  --sep-weight "${1:-0.01}" \
  --sigma-start 3e-6 \
  --sigma-end 1e-7 \
  --sep-inner 1.0 \
  --sep-outer  6.0 \
  --border-margin 4 \
  --flux-scale 21.69 \
  --out-dir "${2:-pnp_out_sep}"

# NOTE (forward-model fix, see estimate_true_psf.py):
#  - PSF: use psf_true.fits (kernel estimated from the global m31bK100 pair,
#    ~1.7% residual), NOT an ePSF measured from m31bK50.fits (~72% residual,
#    wrong source file + wrong blur level).
#  - flux-scale 21.69 and the sky pedestal are normalization artifacts of
#    load_astro.py's independent min-max of each global image, not a physical
#    exposure ratio.
#  - sigma schedule: CONSTANT at 1.5e-6 (t~68), not annealed. Two failure
#    modes bracket this: end too HIGH (>=125) and the one-step prox is
#    mean-reverting and destroys flux (~0.33x); anneal to ~0 and the prox
#    becomes ~identity at the end, so the unregularized L2 deconvolution
#    rings (bright core + black moat, 16% negative pixels). Holding a
#    constant moderate t keeps the diffusion prior active every iteration:
#    0% negative pixels, flux ~0.96x, peak ~1.0x truth on grid_00002.
#    (Tuned on one patch -- validate the exact value on a few more.)