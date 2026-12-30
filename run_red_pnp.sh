#!/usr/bin/env bash
# Run RED/PnP deconvolution with the trained conditional diffusion model on the
# m31bK50 val patches. Parameters are the tuned optimum from the lambda sweep
# (see notes at the bottom). Override any of them from the environment, e.g.
#
#   LAM=0.1 ITERS=600 ./run_red_pnp.sh
#   INDICES=0:64 OUT=red_pnp_val64 ./run_red_pnp.sh
#
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-/opt/conda/miniconda3/envs/py313/bin/python}   # the env with torch
CKPT=${CKPT:-/home/alex/noir_ml/global/ml-decon/checkpoints_cond_diffusion_npy/best.pt}
DATA=${DATA:-/home/alex/noir_ml/global/ml-decon/data/m31bK50}

SPLIT=${SPLIT:-val}
INDICES=${INDICES:-0:16}     # 'lo:hi' slice or '0,5,12' list; val has 1472
PSF_SIGMA=${PSF_SIGMA:-1.8}  # see note [1] -- do NOT use psf_true.fits here
LAM=${LAM:-0.3}              # see note [2]
ITERS=${ITERS:-150}
STEPS=${STEPS:-4}            # see note [2a] -- chain length inside D
T_START=${T_START:-60}       # see note [3] -- keep <= 75
T_END=${T_END:-3}
OUT=${OUT:-red_pnp_out}

echo "ckpt    $CKPT"
echo "data    $DATA  ($SPLIT $INDICES)"
echo "psf     gaussian sigma=$PSF_SIGMA"
echo "opt     lam=$LAM iters=$ITERS steps=$STEPS  t $T_START->$T_END"
echo "out     $OUT"
echo

"$PY" red_pnp_deconvolve.py \
    --ckpt      "$CKPT" \
    --data-dir  "$DATA" \
    --split     "$SPLIT" \
    --indices   "$INDICES" \
    --psf-file  "psf_50_true.fits" \
    --lam       "$LAM" \
    --iters     "$ITERS" \
    --denoise-steps "$STEPS" \
    --t-start   "$T_START" \
    --t-end     "$T_END" \
    --log-every 100 \
    --out-dir   "$OUT" \
    "$@"

echo
echo "wrote $OUT/{patches.png,convergence.png,metrics.csv,${SPLIT}_recon.npy,run_config.json}"

# ---------------------------------------------------------------------------
# [1] psf_true.fits is the WRONG operator for m31bK50 -- it was estimated for
#     the older patches/ dataset. Measured ||A(truth) - y|| / ||y||:
#         psf_true.fits   1.062     <- worse than the init (1.011): the data
#         identity        6.344        term pushes AWAY from the truth
#         gaussian s=1.8  0.173     <- correct to within this coarse 1-D fit
#     sigma=1.8 came from a grid search over a single parametric family; a
#     proper PSF refit would be better and may move the optimal lambda.
#
# [2] RE-TUNED after D was changed from a single Tweedie step to a --denoise-
#     steps chain. The old optimum (0.03) is now badly UNDER-regularized: the
#     chain denoiser is a far stronger operator, so it earns a ~10x larger
#     weight. 16 val patches / 150 iters / 4 steps / psf_50_true.fits, scored
#     with solver_metrics.py (interior sources only):
#
#       lam     conc  int_rmse  edge_rmse  neg%   peak
#       0.003  0.197    0.918     2.977   27.00  0.321
#       0.01   0.337    0.657     2.532   21.54  0.526
#       0.03   0.578    0.158     1.976    9.92  0.886   <- OLD default
#       0.1    0.723    0.075     0.126    5.08  0.966
#       0.3    0.770    0.075     0.112    7.49  0.989   <- new optimum
#       1.0    0.760    0.076     0.196    6.87  0.989
#       truth  0.749    0.000     0.000    7.28  1.000
#
#     At lam=0.3 concentration, neg-fraction and peak ratio all land on the
#     truth's values. Note edge_rmse collapsing 1.98 -> 0.11 between 0.03 and
#     0.1: enough prior weight also suppresses the FFT wraparound at the patch
#     border, which the weaker setting left running.
#
# [2a] --denoise-steps is the fix that made the above possible. steps=1 (the
#     bare Tweedie step) supplies almost no sharpening at ANY t -- see
#     compare_solvers_out/denoiser_characterization.txt. Do not set it to 1.
#
# [3] The checkpoint's identity term was trained with identity_t_max=100, and
#     the operator degrades sharply outside it -- ||D(x)-x||/||x|| on true ideal
#     patches is 0.019 / 0.009 / 0.015 at t = 5 / 20 / 50, 0.216 at t=100, and
#     46.6 at t=200. Keep --t-start at or below ~75.
#
# NOTE ON METRICS: metrics.csv reports RMSE in physical flux (after inverting
# the asinh), so it is dominated by the brightest pixels and is NOT comparable
# to the completeness numbers. For that, run source detection on the saved
# ${SPLIT}_recon.npy.
