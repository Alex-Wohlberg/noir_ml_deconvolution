#!/bin/bash
# Does iterate averaging kill the bright-source halo?
#
# The sky-vs-psf ablation pinned --avg-last 0 --iters 200 to match the run under
# investigation, which is exactly the pair suspected of causing the ring. This
# is the 2x2 over those two knobs, everything else held at the ablation's
# settings and psf_50_true (the only kernel with a valid forward model).
#
# Baseline (200/0) measured there: annulus r=1-3 = 2.27 vs truth 0.021,
# peak/truth 0.796, flux/truth 0.880.
set -euo pipefail

DATA=/home/alex/noir_ml/global/ml-decon/data/m31bK50
OUT=${1:-ablate_avglast}
PY=/opt/conda/miniconda3/envs/py313/bin/python

IDX=88,113,531,648,972,1038,1187,1308   # same corners as run_sky_vs_psf.sh

COMMON="--data-dir $DATA --split val --indices $IDX --psf-file psf_50_true.fits
        --denoise-steps 4 --rho 0.1 --rho-scale 1.04 --eta 1.0 --renoise
        --lam 0.01 --t-max 75 --seed 0 --n-show 0 --no-fits"

mkdir -p "$OUT"
for iters in 200 400; do
  for avg in 0 10; do
    echo "=== iters=$iters avg_last=$avg ==="
    $PY admm_diffusion_deconvolve.py $COMMON --iters "$iters" --avg-last "$avg" \
        --out-dir "$OUT/it${iters}_avg${avg}" \
        2>&1 | tee "$OUT/it${iters}_avg${avg}.log" | grep -E "^\[result\]|^\[avg\]"
  done
done
echo "done -> $OUT"
