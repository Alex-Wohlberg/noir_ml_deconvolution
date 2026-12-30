#!/usr/bin/env bash
# ONE prior, BOTH bands -- the symmetry experiment.
#
# THE IDEA. The GroupNorm two-band run (run_cmd_bands.sh -> cmd_out/) left a
# magnitude-dependent gain that DIFFERS between the bands: slope +0.326 in B
# against +0.170 in V, a differential of +0.156 mag/mag. A differential is
# exactly what a colour cannot absorb: it tilts the CMD with brightness and is
# indistinguishable from a real stellar sequence.
#
# Running the SAME network on both bands makes any prior-induced scale error
# COMMON-MODE by construction, so it cancels in the colour. That is a stronger
# guarantee than making each band individually better, and it needs no
# training -- the wide prior already exists.
#
# WHAT STAYS BAND-SPECIFIC, and why it must:
#   PSF        the operator has to match the data (r50 2.246 B / 2.884 V)
#   zeropoint  physics: PHOTFLAM differs between filters
#   sky        each band's own diffuse level (B 247.466, V 205.32)
#   scale_a    the background-statistics map into the prior's domain
# Only the NETWORK is shared. That is the whole point.
#
# THE PRIOR: m32sim_arms/ckpt_m32sim_f555w_wide
#   4.235M params, dilations (1,2,3,4,6,8,6,4,3,2,1) = 85-px receptive field,
#   norm=NONE, sky-augmented (flux offset log-uniform [1,150]), trained on
#   m32_sim_f555w_p128. Two reasons to expect it to help beyond the symmetry:
#   `--norm none` is the measured fix for absolute-scale destruction
#   (GroupNorm's end-to-end scale slope at t=800 is -5.06, normless 0.964),
#   and the measured defect IS a scale error.
#
# PATCH 128, not 64: the 85-px receptive field saturates on a 64-px patch.
# 16 patches tile the same [768:1280]^2 region, so the catalogue covers
# identical sky to the baseline and the two are directly comparable.
#
# CAVEAT, stated up front: F435W is OUT OF BAND for this prior. Its
# conditioning percentiles come in low at the bright end (99/99.9/100 =
# 0.527/0.618/0.733 against the training set's 0.613/0.728/0.907) while V sits
# much closer. So B is the extrapolation here. The bet is that a CONSISTENT
# bias across both bands hurts a colour less than two inconsistent ones -- and
# that bet is exactly what this run measures.
#
# ITERATIONS: 150, against the baseline's 400. Not a compromise -- the wide
# prior converges roughly 10x faster per iteration: it reaches concentration
# 0.720 by iteration 15, which took the small model ~155. Both arms are
# compared CONVERGED, which is the like-for-like that matters.
#
# Usage:  ./run_cmd_wide_shared.sh          # ~85 min/band under contention
set -euo pipefail
cd "$(dirname "$0")"

PY=/opt/conda/miniconda3/envs/py313/bin/python
ML=/home/alex/noir_ml/global/ml-decon
CK=$ML/m32sim_arms/ckpt_m32sim_f555w_wide/best.pt
OUT=cmd_bands_wide
ITERS=${ITERS:-150}

COMMON=(--prior cond --split val --indices 0:16 --split-norms
        --gain 1.0 --sparse-tau 0
        --rho 0.1 --rho-scale 1.0 --eta 0.0 --avg-last 10
        --denoise-steps 1 --t-max 55 --t-min 1 --lam 0.01 --renoise
        --iters "$ITERS" --n-show 0 --log-every 10)

echo "=== shared wide prior on both bands, $ITERS iters -> $OUT/ ==="
for arm in "f435w:psf_m32_v2_centred.fits:247.466" \
           "f555w:psf_m32v_v2_centred.fits:205.320"; do
  IFS=: read -r band psf sky <<<"$arm"
  echo "--- band $band  psf=$psf  sky=$sky  (prior: f555w_wide, SHARED)"
  # -u: without it Python block-buffers stdout to a redirected file and the
  # log lags the solve by thousands of bytes, so a healthy run looks stalled.
  $PY -u admm_diffusion_deconvolve.py "${COMMON[@]}" \
      --ckpt "$CK" \
      --data-dir "$ML/data/m32_wide_$band" \
      --psf-file "$psf" --sky "$sky" \
      --out-dir "$OUT/$band"
done

echo
echo "=== done -> $OUT/{f435w,f555w}/val_recon.npy ==="
