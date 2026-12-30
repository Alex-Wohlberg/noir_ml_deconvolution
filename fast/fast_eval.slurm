#!/usr/bin/env bash
#SBATCH -J fast_eval
#SBATCH -o fast_eval.%j.out
#SBATCH -e fast_eval.%j.err
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 02:00:00
#SBATCH -A AST24021
#
# Tests the shorter solve on whole frames (rules: fast/RULES.md). Run from $WORK/mycode:
#   sbatch fast/fast_eval.slurm
# In idev first, a few minutes:   BENCH=1 bash fast/fast_eval.slurm
# Writes only new folders, cmd_x145_cross*. RESUMABLE: the same line again.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
module load cuda || true
export PY=${PY:-$WORK/ml-decon/.venv/bin/python} ML_DECON=${ML_DECON:-$WORK/ml-decon}
[ -f solve_frame.py ] && grep -q ONEPROC run_cmd_fullframe.sh || { echo "old scripts here; run fast/push_fast.sh go on the laptop" >&2; exit 1; }
"$PY" -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 'no GPU visible')"
if [ -n "${BENCH:-}" ]; then exec "$PY" -u fast/bench_gpu.py; fi
export ITERS=145 ONEPROC=1 PREFIX=cmd_x145 SEEDS=${SEEDS:-"10 11"} RUNS=${RUNS:-"cross: cross:_ast1 cross:_ast2 cross:_ast3 cross:_ast4"}
bash crossband_eval.slurm
