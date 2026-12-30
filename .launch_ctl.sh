#!/usr/bin/env bash
ML=/home/alex/noir_ml/global/ml-decon; PY=/opt/conda/miniconda3/envs/py313/bin/python
cd /home/alex/noir_ml/mycode
OMP_NUM_THREADS=2 $PY -u admm_diffusion_deconvolve.py --prior cond \
  --ckpt $ML/m32sim_arms/ckpt_m32sim_f555w_wide/best.pt \
  --data-dir $ML/data/m32_sim_f555w_p128 --split val --indices 0:4 \
  --psf-file psf_m32sim_f555w.fits --fit-gain-sky --sparse-tau 0 \
  --iters 60 --denoise-steps 4 --rho 0.1 --rho-scale 1.17 --eta 0.0 \
  --t-max 75 --t-min 1 --avg-last 0 --renoise --lam 0.01 \
  --n-show 0 --no-fits --log-every 20 --out-dir simctl_f555w > simctl_f555w.log 2>&1
