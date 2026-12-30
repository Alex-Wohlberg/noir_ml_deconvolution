#!/bin/bash
# Solve the m31bK50 val patches with each of the three retrained priors.
#
# Knobs are the ones asked for: 1 denoise step, 1000 iters, rho 0.1 with
# rho-scale 1.006, t in [10, 80], eta 1.
#
# What rho-scale 1.006 does over 1000 iterations: rho 0.1 -> 0.1*1.006^999 =
# 39.3, so the matched denoising level sqrt(lam/rho) falls 0.316 -> 0.0159 and
# the timestep anneals off t_max down toward t_min. That anneal IS the
# mechanism (CLAUDE.md 4.2: a flat-rho arm degrades every metric at once), but
# note it is back-loaded -- at iteration 20 rho is still only 0.112 and t is
# pinned at t_max.
#
# Identical solver, operator, PSF, patches and seed across the three; only
# --ckpt changes, so any difference is attributable to the prior alone.
set -u
PY=/opt/conda/miniconda3/envs/py313/bin/python
ARMS=/home/alex/noir_ml/global/ml-decon/m31bK50_arms
DATA=../global/ml-decon/data/m31bK50

# A and B are 0.46M params (~2 s/iter here), C is 4.24M (~12 s/iter). Cheapest
# first so there are numbers to look at before C finishes.
for arm in A_group B_normless C_wide; do
    out=admm_m31bK50_${arm}
    $PY -u admm_diffusion_deconvolve.py \
        --ckpt $ARMS/ckpt_m31bK50_${arm}/best.pt --prior cond \
        --data-dir $DATA --split val --indices 0:16 \
        --psf-file psf_50_true.fits \
        --iters 1000 --denoise-steps 1 --rho 0.1 --rho-scale 1.006 \
        --lam 0.01 --eta 1.0 --t-max 80 --t-min 10 \
        --n-show 8 --log-every 100 --seed 0 \
        --out-dir $out > ${out}.log 2>&1
    echo "$arm done (exit $?)"
done
echo "ALL DONE"
