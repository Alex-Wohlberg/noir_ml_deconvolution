#!/usr/bin/env bash
# Seeded one-at-a-time ADMM sweep on the full-frame two-band configuration.
#
# WHY THIS SHAPE
# --------------
# Every solver knob here was tuned on m31 / single-band. The full-frame two-band
# config has never been swept, and the one knob that WAS carried over (--t-max)
# turned out to be dead on this field: 75 vs 188 moves colour MAD by 0.005-0.011
# and the offset by 0.002, both plausibly inside seed noise.
#
# Which is the point. `noir-ml-admm-seed-envelope` measured that ADMM+--renoise
# is seed-chaotic per pixel, and that seed noise is COMPARABLE TO THE ARM-TO-ARM
# DIFFERENCES. So a single run per config cannot rank anything, and the sweep is
# built around that rather than bolting seeds on afterwards:
#
#   PHASE 1  baseline x NSEEDS, and nothing else. This measures the envelope.
#            Until it is known, no comparison in phase 2 is interpretable.
#   PHASE 2  one-at-a-time variations, each x NSEEDS, read against that envelope.
#
# Run phase 1 and LOOK AT IT before launching phase 2. If the baseline's own
# colour-MAD spread is ~0.03, a config that wins by 0.01 has not won.
#
# COST. Measured from the production run's chunk mtimes on a GH200: ~50 s per
# 32-patch chunk at 450 iters, so a full-frame two-band solve is ~13 min. The
# default grid is 8 configs x 4 seeds = 32 cells ~ 7 h. Resumable at chunk
# granularity, so walltime limits are not fatal -- resubmit and it continues.
#
# WHY FULL FRAME rather than a cut: the m32_fullj_* datasets already exist, so
# there is no make_band_patches.py rebuild, and the metric is then the actual
# production number rather than a proxy with its own sampling noise.
#
# Usage:
#   ./run_admm_sweep.sh plan              # print the grid, touch nothing
#   ./run_admm_sweep.sh baseline          # PHASE 1 -- the envelope
#   ./run_admm_sweep.sh sweep             # PHASE 2 -- the variations
#   ./run_admm_sweep.sh measure           # cmd_forced over every finished cell
#   NSEEDS=6 ./run_admm_sweep.sh baseline # more seeds if the envelope is wide
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-/opt/conda/miniconda3/envs/py313/bin/python}
ML=${ML_DECON:-/home/alex/noir_ml/global/ml-decon}
SWEEP_OUT=${SWEEP_OUT:-admm_sweep}
NSEEDS=${NSEEDS:-4}
CUTS=${CUTS:-100,470}

# The production baseline, from run_cmd_fullframe.sh's own defaults plus the
# ITERS=450 the Sep-22 job actually ran (the script default is 200).
BASE_ITERS=450

# name : extra environment, one knob changed from the baseline
# Chosen as the knobs with evidence of headroom that have NEVER been tried on
# this configuration. --t-max is deliberately absent: measured dead here.
VARIANTS=(
  # +2.5pp completeness for free on m31; the ADMM residuals never converge by
  # construction, so averaging the tail is principled, not a hack. Never tried
  # on the full frame -- run_cmd_fullframe.sh has always passed --avg-last 0.
  "avglast10:AVG_LAST=10"
  # Is 450 even needed? Iterations saturate ~200 on m31. If this ties, every
  # future run is 2.2x cheaper and the saving buys seeds.
  "iters200:ITERS=200"
  # sdpnp measured one Tweedie step per outer iteration winning at 1/10 the
  # cost, with the LOWEST spurious rate. 4 steps here is inherited, not tested.
  "steps1:STEPS=1"
  # recorded as "the only live knob" in the sdpnp work, and never swept here.
  "tmin4:TMIN=4"
  # eta is the scatter culprit on m31 (+34% scatter for +5pp completeness).
  # Included to locate THIS field's position on that trade, not because 0.5 is
  # expected to win.
  "eta05:ETA=0.5"
  # buys the zero-floor and purity at the cost of a faint-end flux bias. Purity
  # is what gates how low --min-dchi2 can go, so this is the depth lever.
  "sparse2:SPARSE=2.0"
  # rho sets sigma=sqrt(lam/rho) and hence which timesteps are visited at all.
  # Given the measured t-misallocation this is the knob most likely to matter.
  "rho03:RHO=0.3"
)

cell_dir () { echo "$SWEEP_OUT/$1_s$2"; }

run_cell () {              # $1 name   $2 seed   $3... env assignments
  local name=$1 seed=$2; shift 2
  local out; out=$(cell_dir "$name" "$seed")
  if [ -f "$out/f555w/val_recon.npy" ]; then
    echo "  [$name s$seed] solved, skipping"; return
  fi
  echo "  [$name s$seed] -> $out"
  # PRIOR=joint pins the two-band checkpoint and the m32_fullj_* datasets.
  # ITERS defaults to the baseline unless a variant overrides it; the `env`
  # ordering matters -- later assignments win, so a variant can shadow it.
  env PRIOR=joint CHUNK=32 ITERS="$BASE_ITERS" SEED="$seed" OUT="$out" \
      "$@" ./run_cmd_fullframe.sh solve
}

measure_cell () {          # $1 name   $2 seed
  local name=$1 seed=$2
  local out; out=$(cell_dir "$name" "$seed")
  [ -f "$out/f555w/val_recon.npy" ] || return 0
  local IFS=,
  for cut in $CUTS; do
    local m="$out/cmd_cut$cut"
    [ -f "$m/cmd_catalogues.npz" ] && continue
    echo "  [$name s$seed] cmd_forced cut=$cut"
    $PY cmd_forced.py --run-dir "$out" --data-prefix m32_fullj \
        --min-dchi2 "$cut" --out-dir "$m" > "$m.log" 2>&1 || {
          echo "    FAILED -- see $m.log" >&2; return 0; }
  done
}

case "${1:-plan}" in
  baseline)
    echo "=== PHASE 1: baseline x $NSEEDS seeds (the envelope) ==="
    for s in $(seq 0 $((NSEEDS - 1))); do run_cell baseline "$s"; done
    echo
    echo ">>> Now run './run_admm_sweep.sh measure' and look at the baseline"
    echo ">>> spread BEFORE launching phase 2. If it is wide, raise NSEEDS."
    ;;
  sweep)
    echo "=== PHASE 2: ${#VARIANTS[@]} variants x $NSEEDS seeds ==="
    for v in "${VARIANTS[@]}"; do
      name=${v%%:*}; envs=${v#*:}
      for s in $(seq 0 $((NSEEDS - 1))); do
        # shellcheck disable=SC2086
        run_cell "$name" "$s" $envs
      done
    done
    ;;
  measure)
    echo "=== cmd_forced over every finished cell, cuts $CUTS ==="
    for s in $(seq 0 $((NSEEDS - 1))); do measure_cell baseline "$s"; done
    for v in "${VARIANTS[@]}"; do
      name=${v%%:*}
      for s in $(seq 0 $((NSEEDS - 1))); do measure_cell "$name" "$s"; done
    done
    echo
    echo ">>> $PY admm_sweep_analyze.py --sweep-dir $SWEEP_OUT"
    ;;
  *)
    echo "ADMM sweep plan"
    echo "  out dir      $SWEEP_OUT"
    echo "  seeds        $NSEEDS   (seed matters because --renoise is on;"
    echo "               with eta=0 the DDIM chain alone is deterministic)"
    echo "  baseline     iters $BASE_ITERS, rho 0.1 x1.05, eta 0, avg-last 0,"
    echo "               steps 4, t-min 1, t-max 188, sparse-tau 0, lam 0.01"
    echo "  cuts         $CUTS"
    echo "  variants     ${#VARIANTS[@]}"
    for v in "${VARIANTS[@]}"; do printf '    %-12s %s\n' "${v%%:*}" "${v#*:}"; done
    echo
    echo "  cells        $(( (${#VARIANTS[@]} + 1) * NSEEDS ))  x ~13 min = "\
         "$(( (${#VARIANTS[@]} + 1) * NSEEDS * 13 / 60 )) h on a GH200"
    echo
    echo "  ORDER:  baseline -> measure -> READ THE ENVELOPE -> sweep -> measure"
    ;;
esac
