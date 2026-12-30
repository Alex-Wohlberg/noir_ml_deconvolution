#!/bin/bash
# Two ADMM configs on the SAME 32 m32/klong val patches, so the patch panels
# and the metrics are directly comparable.
#
#   ds20_eta1       - the stochastic-chain config: ancestral noise at every
#                     DDIM step, and 20 steps so the chain's TERMINAL Tweedie
#                     expectation lands at t=3 instead of t=25.
#   ds4_eta1_rho.03 - the top row of sweep_admm/sweep_metrics.json, 5x cheaper.
#
# Neither uses --avg-last: averaging the final iterates is a Monte-Carlo
# estimate of the posterior MEAN, which undoes the sampling eta pays for.
set -u
PY=/opt/conda/miniconda3/envs/py313/bin/python
CKPT=/home/alex/noir_ml/global/ml-decon/checkpoints_cond_diffusion_npy_m32/best.pt
DATA=/home/alex/noir_ml/global/ml-decon/data/m32_klong_nosky
PSF=psf_klong_epsf.fits
# 32 patches evenly spaced through the 1504-patch val split (23 + 47k).
IDX=23,70,117,164,211,258,305,352,399,446,493,540,587,634,681,728,775,822,869,916,963,1010,1057,1104,1151,1198,1245,1292,1339,1386,1433,1480

run () {   # run <out-dir> <denoise-steps> <rho>
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$PY" -u admm_diffusion_deconvolve.py \
    --prior cond --ckpt "$CKPT" --data-dir "$DATA" \
    --split val --indices "$IDX" --psf-file "$PSF" --split-norms \
    --iters 200 --denoise-steps "$2" --rho "$3" --rho-scale 1.05 --lam 0.01 \
    --eta 1.0 --renoise --t-min 1 --t-max 75 --avg-last 0 \
    --n-show 0 --log-every 25 --no-fits \
    --out-dir "$1" > "$1.log" 2>&1
  echo "=== $1 done (rc=$?) ==="
}

mkdir -p m32_32patch
run m32_32patch/ds4_eta1_rho0.03 4 0.03 &
run m32_32patch/ds20_eta1        20 0.1 &
wait
echo "ALL DONE"
