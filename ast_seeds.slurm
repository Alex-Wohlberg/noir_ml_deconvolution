#!/usr/bin/env bash
#SBATCH -J ast_seeds
#SBATCH -o ast_seeds.%j.out
#SBATCH -e ast_seeds.%j.err
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 04:30:00
#SBATCH -A AST24021
#
# Repeat the joint solver on the clean and artificial-star frames with new random
# seeds, so ast_score.py --ours-seeds can average them. Settings are those of
# cmd_bands_full_joint_sc; only the seed differs. 15 solves x 13.5 min = 3.4 h.
# One seed is finished on every frame before the next starts, so a partial job is
# still usable. RESUMABLE: resubmit the same script if killed.
#
# Submit:  sbatch ast_seeds.slurm          (NEW_SEEDS="10" for one pass, ~70 min)
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load cuda || true
export PY=${PY:-$WORK/ml-decon/.venv/bin/python} ML_DECON=${ML_DECON:-$WORK/ml-decon}
export PRIOR=joint SCALE435=0.745 SCALE555=0.9224 ITERS=${ITERS:-450} CHUNK=${CHUNK:-32}
NEW_SEEDS=${NEW_SEEDS:-"10 11 12"}; FRAMES=${FRAMES:-"clean 1 2 3 4"}
tag () { [ "$1" = clean ] && echo _sc || echo "_sc_ast$1"; }

# check everything before using GPU time
[ -x "$PY" ] || { echo "no python at PY=$PY" >&2; exit 1; }
grep -q SCALE435 run_cmd_fullframe.sh || { echo "run_cmd_fullframe.sh here is the old version without SCALE435; push it again" >&2; exit 1; }
for f in $FRAMES; do for b in f435w f555w; do
  d=$ML_DECON/data/m32_fullj$(tag "$f")_$b
  [ -f "$d/val_observed.npy" ] && [ -f "$d/meta.json" ] || { echo "missing dataset: $d" >&2; exit 1; }
done; done
"$PY" -c "import torch; c=torch.cuda.is_available(); print('torch', torch.__version__, 'cuda', c)
raise SystemExit(0 if c or '${ALLOW_CPU:-}' else 'no GPU visible')"

for q in $NEW_SEEDS; do for f in $FRAMES; do
  export TAG=$(tag "$f") SEED=$q; export OUT=cmd_bands_full_joint${TAG}_s$q
  echo "##### frame $f, seed $q   $(date +%T)"
  ./run_cmd_fullframe.sh
  ./run_cmd_fullframe.sh data      # refuses if the dataset's input scale is wrong
  ./run_cmd_fullframe.sh solve
done; done
echo "ALL DONE $(date +%T)"
