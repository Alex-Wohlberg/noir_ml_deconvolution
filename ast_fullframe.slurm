#!/usr/bin/env bash
#SBATCH -J ast_fullframe
#SBATCH -o ast_fullframe.%j.out
#SBATCH -e ast_fullframe.%j.err
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 02:00:00
#SBATCH -A AST24021
#
# Our solver on the artificial-star frames built by ast_make.py: same prior,
# input scales, iterations and t-max as cmd_bands_full_joint_sc, so the added
# stars are the only difference. The clean frame took 13.5 min; four take ~1 h.
#
# Frame s uses solver seed s-1, so solver randomness is averaged over as well.
# RESUMABLE: finished chunks are skipped, so resubmit the same script if killed.
#
# Submit:  sbatch ast_fullframe.slurm          (SEEDS="1" for a single frame)
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load cuda || true
export PY=${PY:-$WORK/ml-decon/.venv/bin/python} ML_DECON=${ML_DECON:-$WORK/ml-decon}
export PRIOR=joint SCALE435=0.745 SCALE555=0.9224 ITERS=${ITERS:-450} CHUNK=${CHUNK:-32}
SEEDS=${SEEDS:-"1 2 3 4"}

# check everything before using GPU time
[ -x "$PY" ] || { echo "no python at PY=$PY" >&2; exit 1; }
grep -q SCALE435 run_cmd_fullframe.sh || { echo "run_cmd_fullframe.sh here is the old version without SCALE435; push it again" >&2; exit 1; }
for s in $SEEDS; do for b in f435w f555w; do
  f=$ML_DECON/data/m32_fullj_sc_ast${s}_$b
  grep -q "\"artificial_stars\": \"ast$s" "$f/meta.json" 2>/dev/null && [ -f "$f/val_observed.npy" ] || { echo "missing or wrong dataset: $f" >&2; exit 1; }
done; done
"$PY" -c "import torch; c=torch.cuda.is_available(); print('torch', torch.__version__, 'cuda', c)
raise SystemExit(0 if c or '${ALLOW_CPU:-}' else 'no GPU visible')"

for s in $SEEDS; do
  export TAG=_sc_ast$s SEED=$((s-1)) OUT=cmd_bands_full_joint_sc_ast$s
  echo "##### artificial-star frame $s   $(date +%T)"
  ./run_cmd_fullframe.sh
  ./run_cmd_fullframe.sh data      # refuses if the dataset's input scale is wrong
  ./run_cmd_fullframe.sh solve
done
echo "ALL DONE $(date +%T)"
