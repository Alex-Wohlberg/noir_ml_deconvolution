#!/bin/bash
# Controlled 2x2: does the bright-source smoothing come from the DATASET
# (sky-subtracted vs raw) or from the PSF (psf_50_true vs psf_50_epsf)?
#
# The two runs being compared informally differed in BOTH, plus iters/avg-last/
# rho-scale, plus which sky the val indices pointed at. Here everything is
# pinned except the two variables under test, and both datasets are solved on
# the SAME eight corners (the brightest val patches, since the claim is about
# bright sources). Index lists come from corner_match.py.
set -euo pipefail

DATA=/home/alex/noir_ml/global/ml-decon/data
OUT=${1:-ablate_sky_psf}
PY=/opt/conda/miniconda3/envs/py313/bin/python

# same eight corners in both datasets; see corner_match.py
IDX_SKYSUB=88,113,531,648,972,1038,1187,1308
IDX_NOSKY=648,705,1267,1384,1708,1774,1923,2140

# pinned: everything the two informal runs also happened to differ in
COMMON="--split val --denoise-steps 4 --rho 0.1 --rho-scale 1.04 --eta 1.0
        --renoise --lam 0.01 --t-max 75 --iters 200 --avg-last 0 --seed 0
        --n-show 0 --no-fits"

mkdir -p "$OUT"
for psf in psf_50_true psf_50_epsf; do
  for ds in skysub nosky; do
    if [ "$ds" = skysub ]; then dir=$DATA/m31bK50;   idx=$IDX_SKYSUB
    else                       dir=$DATA/m31_nosky; idx=$IDX_NOSKY; fi
    echo "=== $ds x $psf ==="
    $PY admm_diffusion_deconvolve.py --data-dir "$dir" --indices "$idx" \
        --psf-file "$psf.fits" $COMMON --out-dir "$OUT/${ds}_${psf}" \
        2>&1 | tee "$OUT/${ds}_${psf}.log" | grep -E "^\[result\]|^\[psf\]|^\[data\]"
  done
done
echo "done -> $OUT"
