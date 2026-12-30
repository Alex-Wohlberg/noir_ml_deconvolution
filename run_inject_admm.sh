#!/bin/bash
# ADMM on the injected data dirs. ~70 min per seed (200 iters x 20 chain steps
# = 4000 model calls at ~1.05 s each on a 16-patch batch, 4 threads, no GPU).
#
# Restart-safe on purpose: a completed seed is skipped, so if the harness
# restarts this command mid-run it resumes instead of redoing the first seed.
set -u
PY=/opt/conda/miniconda3/envs/py313/bin/python
cd /home/alex/noir_ml/mycode

for s in seed0 seed1; do
  out="inject/$s/admm"
  if [ -f "$out/val_recon.npy" ]; then
    echo "SKIP $s (val_recon.npy already present)"
    continue
  fi
  echo "=== $s START $(date -Is)"
  $PY admm_diffusion_deconvolve.py \
      --data-dir "inject/$s" --indices 0:16 \
      --iters 200 --denoise-steps 20 --rho 0.1 --lam 0.01 \
      --out-dir "$out" --log-every 25
  echo "=== $s END $(date -Is)"
done
echo ALLDONE
