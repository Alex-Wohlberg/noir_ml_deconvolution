#!/bin/bash
# The fully-trained C_wide prior (epoch 527/1000, 4.235M params, 85-px RF)
# through BOTH solver configurations, so it can be placed against A/B at new
# settings and against A/B/fft_best at old settings.
#
# Old settings first: that is the regime where completeness is competitive
# (B went 71.8 -> 77.9 just by moving t_min 10 -> 1), so it is the run that
# decides whether capacity buys anything.
#
# Cost on CPU, 16 patches, ~12 s per model call for this width:
#   old settings  400 iters x 4 denoise steps = 1600 calls  ~5.3 h
#   new settings 1000 iters x 1 denoise step  = 1000 calls  ~3.3 h
set -u
PY=/opt/conda/miniconda3/envs/py313/bin/python
CK=/home/alex/noir_ml/global/ml-decon/m31bK50_arms/ckpt_m31bK50_C_wide/best.pt
DATA=../global/ml-decon/data/m31bK50
COMMON="--ckpt $CK --prior cond --data-dir $DATA --split val --indices 0:16 \
        --psf-file psf_50_true.fits --n-show 8 --log-every 50 --seed 0"

$PY -u admm_diffusion_deconvolve.py $COMMON \
    --iters 400 --denoise-steps 4 --rho 0.1 --rho-scale 1.1 --lam 0.01 \
    --eta 1.0 --t-max 75 --t-min 1 \
    --out-dir admm_m31bK50_C_oldsettings > admm_m31bK50_C_oldsettings.log 2>&1
echo "C old settings done (exit $?)"

$PY -u admm_diffusion_deconvolve.py $COMMON \
    --iters 1000 --denoise-steps 1 --rho 0.1 --rho-scale 1.006 --lam 0.01 \
    --eta 1.0 --t-max 80 --t-min 10 \
    --out-dir admm_m31bK50_C_newsettings > admm_m31bK50_C_newsettings.log 2>&1
echo "C new settings done (exit $?)"
echo ALL DONE
