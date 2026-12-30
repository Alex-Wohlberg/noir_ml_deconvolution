#!/usr/bin/env bash
# Sweep DPS guidance settings on m32, same data/operator/indices as
# admm_sweep_m32.py so score_recon.py can put them in one table.
#
# Axis 1 (zeta)     : the measurement's guidance scale -- the whole question.
# Axis 2 (eta)      : ancestral noise. eta=1 beat eta=0 on every accuracy
#                     column in the ADMM sweep on THIS field, the opposite of
#                     the m31 result, so it has to be re-checked here.
# Axis 3 (guidance) : classifier-free guidance on the CONDITIONING, which is a
#                     different knob from zeta and composes with it.
# Axis 4 (init)     : full chain from noise vs a warm start from the observed.
set -u
PY=/opt/conda/miniconda3/envs/py313/bin/python
OUT=dps_m32
STEPS=${STEPS:-300}
mkdir -p $OUT

run() {  # run <tag> <extra args...>
  tag=$1; shift
  if [ -f "$OUT/$tag/val_recon.npy" ]; then echo "[cached] $tag"; return; fi
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 $PY -u dps_cond_m32.py \
      --split-norms --steps "$STEPS" --log-every 100 --no-fits --n-show 0 \
      --out-dir "$OUT/$tag" "$@" > "$OUT/$tag.log" 2>&1 \
    && echo "[ok] $tag" || echo "[FAIL] $tag  (see $OUT/$tag.log)"
}
export -f run; export PY OUT STEPS

{
  for z in 0.1 0.3 1.0 3.0 10.0; do echo "z$z --zeta $z"; done
  echo "z1.0_eta1 --zeta 1.0 --eta 1.0"
  echo "z3.0_eta1 --zeta 3.0 --eta 1.0"
  echo "z1.0_cfg2 --zeta 1.0 --guidance 2.0"
  echo "z1.0_cfg0 --zeta 1.0 --guidance 0.0"
  echo "z1.0_warm --zeta 1.0 --init observed --t-start 500"
  echo "z3.0_warm --zeta 3.0 --init observed --t-start 500"
  echo "z1.0_nocap --zeta 1.0 --step-cap 0"
} | xargs -P "${JOBS:-4}" -I{} bash -c 'run {}'

$PY score_recon.py $OUT/*/ sweep_admm/ds4_eta1_rho0.03 sweep_admm/ds8_eta1 \
    sweep_admm/ds4_eta1 --json-out $OUT/dps_metrics.json
