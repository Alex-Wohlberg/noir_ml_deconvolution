#!/usr/bin/env bash
ML=/home/alex/noir_ml/global/ml-decon; PY=/opt/conda/miniconda3/envs/py313/bin/python
cd /home/alex/noir_ml/mycode
D=$ML/data/m32_sim_f435w_p128
# OUT-OF-BAND arm: the f555w prior on f435w sim patches.
# --split-norms: the stored patches decode with their OWN (f435w) norm, the
# NETWORK encodes/decodes in the norm it was trained in. Everything else is
# byte-identical to sim435_new_proper, so the CHECKPOINT is the only variable.
OMP_NUM_THREADS=$(nproc) $PY -u admm_diffusion_deconvolve.py --prior cond \
  --ckpt $ML/m32sim_arms/ckpt_m32sim_f555w_wide/best.pt \
  --data-dir $D --split val --indices 0:4 --psf-file psf_m32sim_f435w.fits \
  --split-norms \
  --fit-gain-sky --sparse-tau 0 --iters 200 --denoise-steps 4 --rho 0.1 \
  --rho-scale 1.05 --eta 0.0 --t-max 75 --t-min 1 --avg-last 0 --renoise \
  --lam 0.01 --n-show 0 --no-fits --log-every 25 \
  --out-dir sim435_xband_f555w > sim435_xband_f555w.log 2>&1
