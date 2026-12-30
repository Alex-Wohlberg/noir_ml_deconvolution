#!/usr/bin/env bash
# ADMM tuning sweep: is one denoising step enough, and what should rho be?
#
# ---------------------------------------------------------------------------
# WHY THE GRID LOOKS LIKE THIS
#
# rho enters the solver TWICE, and a naive rho scan confounds the two:
#
#   1. the x-update ridge   (conj(K)B + rho F(z-u)) / (|K|^2 + rho)
#      -- how much the exact data solve trusts the split.
#   2. the timestep         sigma_z = sqrt(lam/rho), matched to sigma(t)
#      -- how hard the prior denoises. See admm_diffusion_deconvolve.py:964:
#         the timestep is NOT set by --t-max, it is set by this ratio.
#
# So this sweep separates them:
#   Block B  scans rho with lam PROPORTIONAL to rho  -> sigma_z pinned, t pinned,
#            only the ridge moves.       (the split/trust axis)
#   Block C  scans lam at fixed rho      -> sigma_z moves, t moves.
#                                          (the depth axis)
#
# The 1-step-vs-chain question needs two lines, not one:
#   Block A  cost-matched diagonal  iters*steps = 1600 model calls
#            + iteration-matched column at iters=200
#   Read it as a 2x2:
#     it200_ds1 ~= it200_ds8            -> the chain is inert per iteration
#     it1600_ds1 >= it200_ds8           -> iterations dominate, use ds=1 and
#                                          spend the budget on outer iterations
#     it200_ds8 > it1600_ds1            -> the chain is genuinely doing work
#   Either line alone is ambiguous; that is why both are here.
#
# CONTROLLED ACROSS EVERY ARM (do not let these drift):
#   --sparse-tau 0   the script default is 2.0, which hard-thresholds the
#                    background floor. Leaving it on scores the threshold
#                    instead of the solver. Apply significance cuts AFTER, to
#                    every arm equally.
#   --rho-scale 1.0  continuation is a crutch for running too few iterations
#                    and it makes rho un-attributable (it COMPOUNDS).
#   --eta 0.0        eta is the known photometric-scatter culprit; it is not
#                    on trial here.
#   --avg-last 10    ON deliberately. The z-update is stochastic and
#                    non-contractive, so single iterates carry noise that
#                    would otherwise be charged to whichever arm has the
#                    shortest chain. Averaging removes that confound.
#
# ---------------------------------------------------------------------------
# USAGE
#   ./admm_tune_sweep.sh smoke          # 3 iters/arm, validates every command
#   ./admm_tune_sweep.sh                # the real run (profile f555w)
#   PROFILE=klong ./admm_tune_sweep.sh  # the historical m32 benchmark field
#   BLOCKS=A ./admm_tune_sweep.sh       # just the denoise-steps question
#
# Resumable: an arm with val_recon.npy already written is skipped, so a job
# that hits its walltime can be resubmitted verbatim.
#
# Paths come from the environment so this runs unchanged on Vista:
#   ML_DECON  root of the shared repo (default: the local checkout)
#   PY        python interpreter
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-/opt/conda/miniconda3/envs/py313/bin/python}
ML_DECON=${ML_DECON:-/home/alex/noir_ml/global/ml-decon}
PROFILE=${PROFILE:-f555w}
BLOCKS=${BLOCKS:-ABC}

# --- field profiles --------------------------------------------------------
# gain/sky are NOT cosmetic. Every earlier m32-sim run used a wrong gain/sky
# and had to be thrown away; the fitted values below come from the same
# block-mean fit admm_f555_skyaug.sh documents.
case "$PROFILE" in
  f555w)
    DATA=$ML_DECON/data/m32_sim_f555w
    CKPT=$ML_DECON/checkpoints_cond_m32sim_f555w/best.pt
    PSF=psf_m32sim_f555w.fits
    # 16 patches STRIDED across the field: the first 16 stored patches overlap
    # 50% and are not 16 independent samples of the sky gradient.
    IDX=0,31,62,93,124,155,186,217,248,279,310,341,372,403,434,465
    FIELD=(--gain 0.809 --sky auto)
    SCORE_GAIN=0.809
    ;;
  klong)
    DATA=$ML_DECON/data/m32_klong_nosky
    CKPT=$ML_DECON/checkpoints_cond_diffusion_npy_m32/best.pt
    PSF=psf_klong_epsf.fits
    IDX=94,282,470,658,846,1034,1222,1410
    FIELD=(--split-norms)
    SCORE_GAIN=1.0
    ;;
  *) echo "unknown PROFILE=$PROFILE (want f555w|klong)" >&2; exit 2 ;;
esac

if [[ "${1:-}" == "smoke" ]]; then
  OUT=admm_tune_smoke; SMOKE=1; TAG="SMOKE -- command-line validation only"
else
  OUT=admm_tune_$PROFILE; SMOKE=0; TAG="full sweep, profile=$PROFILE"
fi
mkdir -p "$OUT"
MANIFEST=$OUT/manifest.tsv
[ -f "$MANIFEST" ] || printf 'tag\tblock\titers\tsteps\trho\tlam\tcalls\n' > "$MANIFEST"

COMMON=(--data-dir "$DATA" --ckpt "$CKPT" --psf-file "$PSF"
        --prior cond --split val --indices "$IDX" "${FIELD[@]}"
        --sparse-tau 0 --rho-scale 1.0 --eta 0.0 --avg-last 10
        --t-min 1 --t-max 55 --renoise
        --n-show 0 --log-every 50 --no-fits --seed 0)

# run <tag> <block> <iters> <steps> <rho> <lam>
run() {
  local tag=$1 block=$2 iters=$3 steps=$4 rho=$5 lam=$6
  local calls=$((iters * steps))
  if grep -qP "^$tag\t" "$MANIFEST"; then :; else
    printf '%s\t%s\t%d\t%d\t%s\t%s\t%d\n' \
      "$tag" "$block" "$iters" "$steps" "$rho" "$lam" "$calls" >> "$MANIFEST"
  fi
  if [ -f "$OUT/$tag/val_recon.npy" ]; then
    echo "[cached] $tag"; return
  fi
  [ "$SMOKE" = 1 ] && iters=3
  echo "--- $tag  (block $block, iters=$iters steps=$steps rho=$rho lam=$lam," \
       "sigma_z=$($PY -c "print(f'{($lam/$rho)**0.5:.4f}')") calls=$((iters*steps)))"
  $PY -u admm_diffusion_deconvolve.py "${COMMON[@]}" \
      --iters "$iters" --denoise-steps "$steps" --rho "$rho" --lam "$lam" \
      --out-dir "$OUT/$tag" > "$OUT/$tag.log" 2>&1 \
    && echo "[ok] $tag" || { echo "[FAIL] $tag -- see $OUT/$tag.log"; tail -20 "$OUT/$tag.log"; }
}

echo "=== $TAG -> $OUT/ ==="
echo "    data=$DATA"
echo "    ckpt=$CKPT"
echo

# --- Block A: the denoise-steps question -----------------------------------
# sigma_z pinned at sqrt(0.01/0.1) = 0.316 for every arm, so cost is the ONLY
# variable. This is the pinning that Phase 10 established is necessary: without
# it, longer chains also run at a different effective noise level and the
# comparison means nothing.
if [[ $BLOCKS == *A* ]]; then
  echo "### Block A -- chain length at pinned sigma_z=0.316"
  # cost-matched diagonal: 1600 model calls each
  run A_it1600_ds1  A 1600  1 0.1 0.01
  run A_it800_ds2   A  800  2 0.1 0.01
  run A_it400_ds4   A  400  4 0.1 0.01
  run A_it200_ds8   A  200  8 0.1 0.01
  run A_it100_ds16  A  100 16 0.1 0.01
  # iteration-matched column: 200 outer iterations each
  run A_it200_ds1   A  200  1 0.1 0.01
  run A_it200_ds2   A  200  2 0.1 0.01
  run A_it200_ds4   A  200  4 0.1 0.01
  run A_it200_ds16  A  200 16 0.1 0.01
fi

# --- Block B: rho at CONSTANT sigma_z --------------------------------------
# lam = 0.1*rho holds lam/rho = 0.1, so the matched timestep is identical in
# every arm and the only thing moving is the ridge |K|^2 + rho. This is the
# only way to read rho as "how much do I trust the data solve".
if [[ $BLOCKS == *B* ]]; then
  echo "### Block B -- rho at pinned sigma_z (lam = 0.1*rho)"
  run B_rho0.01  B 200 4 0.01 0.001
  run B_rho0.03  B 200 4 0.03 0.003
  run B_rho0.1   B 200 4 0.1  0.01
  run B_rho0.3   B 200 4 0.3  0.03
  run B_rho1.0   B 200 4 1.0  0.1
fi

# --- Block C: depth, at fixed rho ------------------------------------------
# lam alone -> sigma_z = sqrt(lam/rho) -> the matched t. WATCH FOR CLAMPING:
# once sqrt(lam/rho) exceeds sigma(t_max) the solver pins t at t_max and the
# top arms become duplicates. admm_tune_report.py greps the logs for that
# warning and flags the row; a flagged row is not a data point.
if [[ $BLOCKS == *C* ]]; then
  echo "### Block C -- denoising depth at rho=0.1"
  run C_lam0.001 C 200 4 0.1 0.001
  run C_lam0.003 C 200 4 0.1 0.003
  run C_lam0.01  C 200 4 0.1 0.01
  run C_lam0.03  C 200 4 0.1 0.03
  run C_lam0.1   C 200 4 0.1 0.1
  run C_lam0.3   C 200 4 0.1 0.3
fi

echo
echo "=== scoring (one metric path, truth's detection cut, every arm) ==="
$PY score_recon.py "$OUT"/*/ \
    --data-dir "$DATA" --psf-file "$PSF" --indices "$IDX" \
    --gain "$SCORE_GAIN" --json-out "$OUT/metrics.json"

echo
$PY admm_tune_report.py "$OUT"
