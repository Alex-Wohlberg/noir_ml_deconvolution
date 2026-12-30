#!/usr/bin/env bash
ML=/home/alex/noir_ml/global/ml-decon; PY=/opt/conda/miniconda3/envs/py313/bin/python
cd /home/alex/noir_ml/mycode
CK=$ML/m32sim_arms/ckpt_m32sim_f435w_wide/best.pt
D=$ML/data/m32_sim_f435w_p128
# A) identical to the settings the OLD (epoch-46) checkpoint failed under
OMP_NUM_THREADS=3 $PY -u admm_diffusion_deconvolve.py --prior cond --ckpt $CK \
  --data-dir $D --split val --indices 0:4 --psf-file psf_m32sim_f435w.fits \
  --fit-gain-sky --sparse-tau 0 --iters 60 --denoise-steps 4 --rho 0.1 \
  --rho-scale 1.17 --eta 0.0 --t-max 75 --t-min 1 --avg-last 0 --renoise \
  --lam 0.01 --n-show 0 --no-fits --log-every 20 \
  --out-dir sim435_new_compressed > sim435_new_compressed.log 2>&1 &
# B) the confirmed ef200x4 schedule -- the real answer
OMP_NUM_THREADS=4 $PY -u admm_diffusion_deconvolve.py --prior cond --ckpt $CK \
  --data-dir $D --split val --indices 0:4 --psf-file psf_m32sim_f435w.fits \
  --fit-gain-sky --sparse-tau 0 --iters 200 --denoise-steps 4 --rho 0.1 \
  --rho-scale 1.05 --eta 0.0 --t-max 75 --t-min 1 --avg-last 0 --renoise \
  --lam 0.01 --n-show 0 --no-fits --log-every 25 \
  --out-dir sim435_new_proper > sim435_new_proper.log 2>&1 &
wait
