#!/usr/bin/env bash
# Does a Poisson data term rescue the faint end of DPS?
#
# The L2 term in dps_cond_m32.py weights every pixel equally, so its gradient
# is set by the brightest stars. The Poisson term weights each pixel by
# 1/(b+c). The sweep's MAIN axis is therefore c, not zeta: c is how hard the
# faint end is reweighted, and c -> inf is the L2 baseline by construction.
#
#   auto      per patch, 3x the sigma-clipped sky noise (0.003 - 0.054 here)
#   0.001     below every patch's sky noise -- maximally aggressive
#   0.01      ~ the median pixel value
#   0.1       ~ the 99th percentile -- should reproduce L2
#
# zeta and eta are carried over from the L2 sweep rather than re-swept:
# poisson_rel is scaled to reduce exactly to l2_rel, so zeta means the same
# thing under both. eta=1 won every accuracy column in the L2 sweep.
set -u
PY=/opt/conda/miniconda3/envs/py313/bin/python
OUT=dps_m32_pois
STEPS=${STEPS:-300}
mkdir -p $OUT

run() {
  tag=$1; shift
  if [ -f "$OUT/$tag/val_recon.npy" ]; then echo "[cached] $tag"; return; fi
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 $PY -u dps_cond_m32.py \
      --split-norms --steps "$STEPS" --log-every 100 --no-fits --n-show 0 \
      --data-loss poisson --out-dir "$OUT/$tag" "$@" > "$OUT/$tag.log" 2>&1 \
    && echo "[ok] $tag" || echo "[FAIL] $tag  (see $OUT/$tag.log)"
}
export -f run; export PY OUT STEPS

{
  echo "auto_z1        --pois-c auto  --zeta 1.0"
  echo "auto_z3        --pois-c auto  --zeta 3.0"
  echo "auto_z1_eta1   --pois-c auto  --zeta 1.0 --eta 1.0"
  echo "c0.001_z1      --pois-c 0.001 --zeta 1.0"
  echo "c0.01_z1       --pois-c 0.01  --zeta 1.0"
  echo "c0.1_z1        --pois-c 0.1   --zeta 1.0"
  echo "auto_z3_eta1   --pois-c auto  --zeta 3.0 --eta 1.0"
} | xargs -P "${JOBS:-4}" -I{} bash -c 'run {}'

$PY score_recon.py $OUT/*/ dps_m32/z1.0 dps_m32/z1.0_eta1 \
    sweep_admm/ds4_eta1_rho0.03 --json-out $OUT/pois_metrics.json
