#!/usr/bin/env bash
ML=/home/alex/noir_ml/global/ml-decon; PY=/opt/conda/miniconda3/envs/py313/bin/python
cd /home/alex/noir_ml/mycode
# wait for the running cross-band arm so the two do not fight over 8 cores
while pgrep -f 'out-dir sim435_xband_f555w' >/dev/null; do sleep 20; done
D=$ML/data/m32_sim_f435w_p128
# SKY-AUG A/B. ckpt_m32sim_f555w_wide_noaug is the same architecture, same
# training data, the SAME epoch (143) as ckpt_m32sim_f555w_wide, differing only
# in --sky-aug. So sky augmentation is the single variable.
OMP_NUM_THREADS=$(nproc) $PY -u admm_diffusion_deconvolve.py --prior cond \
  --ckpt $ML/m32sim_arms/ckpt_m32sim_f555w_wide_noaug/best.pt \
  --data-dir $D --split val --indices 0:4 --psf-file psf_m32sim_f435w.fits \
  --split-norms \
  --fit-gain-sky --sparse-tau 0 --iters 200 --denoise-steps 4 --rho 0.1 \
  --rho-scale 1.05 --eta 0.0 --t-max 75 --t-min 1 --avg-last 0 --renoise \
  --lam 0.01 --n-show 0 --no-fits --log-every 25 \
  --out-dir sim435_xband_noaug > sim435_xband_noaug.log 2>&1
