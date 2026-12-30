#!/usr/bin/env bash
ML=/home/alex/noir_ml/global/ml-decon; PY=/opt/conda/miniconda3/envs/py313/bin/python
cd /home/alex/noir_ml/mycode
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 $PY -u admm_diffusion_deconvolve.py --prior cond \
  --ckpt $ML/m32sim_arms/ckpt_m32sim_f435w_wide/best.pt \
  --data-dir $ML/data/m32_sim_f435w_p128 --split val --indices 0:4 \
  --psf-file psf_m32sim_f435w.fits --fit-gain-sky --sparse-tau 0 \
  --iters 60 --denoise-steps 4 --rho 0.1 --rho-scale 1.17 --eta 0.0 \
  --t-max 75 --t-min 1 --avg-last 0 --renoise --lam 0.01 \
  --n-show 0 --no-fits --log-every 10 --out-dir simcheck_out > simcheck.log 2>&1 &
OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 $PY -u admm_diffusion_deconvolve.py --prior cond \
  --ckpt $ML/m32sim_arms/ckpt_m32sim_f435w_wide/best.pt \
  --data-dir $ML/data/m32_bm_f435w --split val --indices 0:16 --split-norms \
  --psf-file psf_m32_v2_centred.fits --gain 1.0 --sky 147.27 --sparse-tau 0 \
  --iters 200 --denoise-steps 4 --rho 0.1 --rho-scale 1.05 --eta 0.0 \
  --t-max 75 --t-min 1 --avg-last 0 --renoise --lam 0.01 \
  --n-show 0 --log-every 10 --out-dir cmd_bands_bm/f435w > cmd_bands_bm/f435w.log 2>&1 &
wait
