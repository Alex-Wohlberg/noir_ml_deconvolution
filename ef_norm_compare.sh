#!/usr/bin/env bash
# Run the session's best f555 checkpoints on the MEASURED m32 ef frame and
# compare against l160, the rival deconvolution.
#
# l160 IS NOT A TRUTH. It is another group's deconvolution of the same real
# data (m32b_phase_v2l160.fits). Every agreement column is symmetric; "closer
# to l160" is not "more correct". The objective column is fwd_resid -- how well
# each image reproduces the MEASURED ef frame through the forward operator.
#
# ARMS. All three are the SAME architecture family on the SAME ef patches
# (data/m32_ef_v2_f555w, ef normalized into the f555 flux domain), differing
# only in the checkpoint:
#   GroupNorm  ef_out/v2_f555w          ALREADY COMPUTED, checkpoints_cond_m32sim_f555w
#   normless   ef_out/v2_f555w_normless
#   skyaug_v2  ef_out/v2_f555w_skyaug_v2
#
# WHY THESE SOLVER SETTINGS AND NOT THE PARETO-BEST ONES. Every flag below is
# copied verbatim from ef_out/v2_f555w/config.json, because that arm is already
# computed and re-running it would cost a third of the total for nothing. The
# pareto sweep's best config (avg-last 10, ns8, t-max 55) would very likely
# score better in absolute terms, but mixing it in here would confound the
# checkpoint against the solver -- and this session already measured that pure
# checkpoint-to-checkpoint RNG drift is large enough to fake an effect
# (bkg0 -0.770, t=3.60, from a denoiser proven to be a no-op). Comparability is
# worth more than absolute performance. Re-run all three at pareto settings if
# the absolute number is what is wanted.
#
# --sparse-tau 0 IS LOAD-BEARING. ef_out/v2_f555w predates that flag, so it ran
# with no sparsity prox. The script now DEFAULTS TO 2.0, so omitting it here
# would silently give the two new arms a hard threshold the baseline never had.
#
# DOMAIN CAVEAT: these checkpoints are trained on m32_sim_f555w -- SIMULATED
# f555 patches. The ef frame is REAL data in a different band. make_ef_patches
# bridges the flux domain by matching background statistics (see the dataset's
# meta.json), but sim->real and f555->ef are both real transfers and the
# absolute calibration should not be trusted; that is exactly why
# compare_ef_all fits a gain AND offset per panel before scoring.
set -euo pipefail
cd "$(dirname "$0")"

export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8   # box has 8 cores, torch defaults 4
PY=/opt/conda/miniconda3/envs/py313/bin/python
DATA=/home/alex/noir_ml/global/ml-decon/data/m32_ef_v2_f555w
CK=/home/alex/noir_ml/global/ml-decon
PSF=/home/alex/noir_ml/mycode/psf_m32_v2_centred.fits

COMMON=(--data-dir "$DATA" --split val --indices 0:64 --psf-file "$PSF"
        --prior cond --split-norms --gain 1.0 --sky 106.573
        --iters 200 --denoise-steps 4 --rho 0.1 --rho-scale 1.05
        --eta 0.0 --avg-last 0 --t-max 75 --t-min 1 --lam 0.01 --renoise
        --clamp 0.0 1.0 --seed 0 --weights ema --sparse-tau 0 --n-show 0)

for arm in normless:checkpoints_m32_normless \
           skyaug_v2:checkpoints_m32_skyaug_v2; do
  name=${arm%%:*}; ckdir=${arm##*:}
  out=ef_out/v2_f555w_$name
  if [[ -f "$out/val_recon.npy" ]]; then echo "[skip] $out exists"; continue; fi
  echo "=== arm $name ($ckdir) -> $out"
  $PY admm_diffusion_deconvolve.py "${COMMON[@]}" \
      --ckpt "$CK/$ckdir/best.pt" --out-dir "$out"
done

echo
echo "=== comparison figure + table -> ef_out/cmp_norm ==="
$PY compare_ef_all.py \
    --arm "GroupNorm=ef_out/v2_f555w:m32_ef_v2_f555w" \
    --arm "normless=ef_out/v2_f555w_normless:m32_ef_v2_f555w" \
    --arm "normless+skyaug=ef_out/v2_f555w_skyaug_v2:m32_ef_v2_f555w" \
    --out ef_out/cmp_norm --stretch asinh
