#!/bin/bash
# Why is frac 0.1 WORSE than frac 0.3? Shorter budget, full solver logs kept,
# so the trajectory is visible. If the anomaly is instability it should show
# up here too; if it only appears at 1500 iters it is a late-stage blow-up.
cd /home/alex/noir_ml/mycode || exit 1
PY=/opt/conda/miniconda3/envs/py313/bin/python
for F in 0.3 0.1; do
  for S in 0 1; do
    echo "=== score frac=$F seed=$S ==="
    $PY graikos_deconvolve.py \
      --input patches/blurry/fits/grid_00002_original.fits \
      --truth patches/sharp/fits/grid_00002_original.fits \
      --reg score --iters 400 --l1-thresh 8e-7 --prior-frac $F --seed $S \
      --out-dir ablate/probe_f${F}_s${S} 2>&1 | grep -E "it |result"
  done
done
echo DONE
