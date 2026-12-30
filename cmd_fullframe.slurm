#!/usr/bin/env bash
#SBATCH -J cmd_fullframe
#SBATCH -o cmd_fullframe.%j.out
#SBATCH -e cmd_fullframe.%j.err
#SBATCH -p gh                 # Vista GH200 queue -- check `sinfo` for yours
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 04:00:00
#SBATCH -A CHANGEME           # <-- your allocation; `sacctmgr show assoc user=$USER`
#
# Full-frame two-band reconstruction for the colour-magnitude diagram.
# Modelled on admm_tune.slurm, which is the template that already works here.
#
# Submit:   sbatch cmd_fullframe.slurm
# Interact: idev -p gh -N 1 -n 1 -t 2:00:00   then ./run_cmd_fullframe.sh solve
#
# RESUMABLE. Chunks that already have a val_recon.npy are skipped, so if this
# hits the walltime just resubmit the identical script and it continues. Only
# the chunk in flight is lost.
#
# WHAT IT BUYS: the CMD currently uses 6.2% of the frame (a 512^2 cut of a
# 2048^2 image). Full frame is ~16x the stars -- ~7,400 at sigma<0.05 against
# the present 461 -- which is what turns the per-magnitude scatter comparison
# from a 6-bin eyeball into a statistical claim.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

# --- adjust these to Vista's layout (same three as admm_tune.slurm) --------
module load cuda || true
# CORRECTED 2026-09-16: this defaulted to $WORK/conda/envs/py313/bin/python,
# which does not exist on Vista -- that path is the LOCAL workstation's conda
# env, copied into this file by hand and never adjusted. Vista's interpreter is
# ml-decon's uv venv (cpython 3.12, aarch64). Checked below rather than left to
# fail three lines later with a confusing traceback.
export PY=${PY:-$WORK/ml-decon/.venv/bin/python}
export ML_DECON=${ML_DECON:-$WORK/ml-decon}
# --------------------------------------------------------------------------
[ -x "$PY" ] || { echo "PY=$PY is not executable. On Vista the interpreter is
  \$WORK/ml-decon/.venv/bin/python (a uv venv). Find it with:
     ls -l \$WORK/ml-decon/.venv/bin/python
  and re-submit with  PY=<that path> sbatch cmd_fullframe.slurm" >&2; exit 1; }

export ITERS=${ITERS:-450}
export CHUNK=${CHUNK:-32}     # a GH200 has the memory for wider chunks than CPU
# PRIOR selects the arm; see run_cmd_fullframe.sh. TMAX is left unset on purpose
# so the driver applies its per-prior default (188 for joint, 75 otherwise).
export PRIOR=${PRIOR:-joint}
# Optional input-scale fix (see run_cmd_fullframe.sh); all unset = old behaviour.
export SCALE435=${SCALE435:-} SCALE555=${SCALE555:-} TAG=${TAG:-}
export OUT=${OUT:-cmd_bands_full_$PRIOR$TAG}

echo "host=$(hostname)  prior=$PRIOR  iters=$ITERS  chunk=$CHUNK  out=$OUT"
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
./run_cmd_fullframe.sh          # print the resolved plan into the job log

# The datasets are small and CPU-bound to build; do it here so the job is
# self-contained, and it is a no-op if they already exist. The probe dir has to
# be the one THIS prior uses -- checking the shared arm's dataset would skip the
# build for every other arm and then fail in the solve.
case "$PRIOR" in
  joint) PROBE=m32_fullj${TAG}_f555w ;;
  *)     PROBE=m32_full${TAG}_f555w ;;
esac
# With explicit scales always go through the data step: it skips what exists,
# and refuses if an existing dataset was built with a different scale.
if [ -n "$SCALE435$SCALE555" ] || [ ! -d "$ML_DECON/data/$PROBE" ]; then
  ./run_cmd_fullframe.sh data
fi

./run_cmd_fullframe.sh solve

echo
# One prefix per band. The matched arm normalizes B into ITS OWN prior's domain
# (m32_fullbm_f435w) and V into the f555w one (m32_full_f555w), so a single
# prefix covers only the other two arms. cmd_two_band.resolve_prefix takes a
# "B,V" pair for exactly this, and getting it wrong does NOT crash -- it scores
# B against V's normalization, a ~1.5x flux error that reads as a colour offset.
case "$PRIOR" in
  joint)   PFX=m32_fullj$TAG ;;
  matched) PFX=m32_fullbm$TAG,m32_full$TAG ;;
  *)       PFX=m32_full$TAG ;;
esac
echo "Then, back on any machine:"
echo "  python cmd_forced.py --run-dir $OUT --data-prefix $PFX --min-dchi2 470 --out-dir cmd_out_${PRIOR}_snr470"
echo "  python cmd_quality_figure.py --run-dir $OUT --data-prefix $PFX"
