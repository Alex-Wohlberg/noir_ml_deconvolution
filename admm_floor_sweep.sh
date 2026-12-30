#!/usr/bin/env bash
# Drive the ADMM background floor to zero on the flat-background patches.
#
# The ADMM leaves sigma 0.00072 where the truth sits on exact 0.0 (and 0% of
# its pixels are exactly zero against the truth's ~95%). Nothing in the
# objective penalises a small non-zero: the data term actively PREFERS the
# floor -- deleting it makes ||Az-b|| worse, because it is fitting noise --
# so the lever has to be prior-side. That is --sparse-tau, a hard threshold
# at K x the iterate's own background sigma, composed after the diffusion
# chain in the z-update.
#
# The cost to watch is completeness: the same threshold that removes the
# floor removes faint real sources. Read bkg0/zero% against compl%/spur%.
set -u
PY=/opt/conda/miniconda3/envs/py313/bin/python
CKPT=/home/alex/noir_ml/global/ml-decon/checkpoints_cond_diffusion_npy_m32/best.pt
DATA=/home/alex/noir_ml/global/ml-decon/data/m32_klong_nosky
IDX=94,282,470,658,846,1034,1222,1410
OUT=admm_floor
mkdir -p $OUT

run() {
  tag=$1; shift
  [ -f "$OUT/$tag/val_recon.npy" ] && { echo "[cached] $tag"; return; }
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 $PY -u admm_diffusion_deconvolve.py \
      --prior cond --ckpt "$CKPT" --data-dir "$DATA" --split val \
      --indices "$IDX" --psf-file psf_klong_epsf.fits --split-norms \
      --iters 200 --denoise-steps 4 --rho 0.1 --rho-scale 1.05 --lam 0.01 \
      --eta 1.0 --t-min 1 --t-max 75 --renoise \
      --n-show 0 --log-every 200 --no-fits --out-dir "$OUT/$tag" "$@" \
      > "$OUT/$tag.log" 2>&1 \
    && echo "[ok] $tag" || echo "[FAIL] $tag (see $OUT/$tag.log)"
}
export -f run; export PY CKPT DATA IDX OUT

{
  echo "base"
  echo "nonneg --nonneg"
  for k in 0.5 1.0 2.0 3.0; do echo "tau$k --sparse-tau $k --sparse-mode hard"; done
  echo "tau1.0_soft --sparse-tau 1.0 --sparse-mode soft"
  echo "tau1.0_nn --sparse-tau 1.0 --sparse-mode hard --nonneg"
  echo "tau2.0_nn --sparse-tau 2.0 --sparse-mode hard --nonneg"
} | xargs -P "${JOBS:-2}" -I{} bash -c 'run {}'

$PY score_recon.py $OUT/*/ sweep_admm/ds4_eta1 --json-out $OUT/floor_metrics.json
