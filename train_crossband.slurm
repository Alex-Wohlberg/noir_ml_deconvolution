#!/usr/bin/env bash
#SBATCH -J crossband
#SBATCH -o crossband.%x.%j.out
#SBATCH -e crossband.%x.%j.err
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 16:00:00
#SBATCH -A AST24021
#
# Trains one arm of the two-band prior (see train_crossband.py). RESUMABLE:
# resubmit the same line if it is killed; it continues from last.pt.
#
#   sbatch -J cross --export=ALL,ARM=cross train_crossband.slurm
#   sbatch -J solo  --export=ALL,ARM=solo  train_crossband.slurm
# In idev first:   ARM=cross SANITY=1 bash train_crossband.slurm      (a few minutes, saves nothing)
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
module load cuda || true
PY=${PY:-$WORK/ml-decon/.venv/bin/python}; ARM=${ARM:?set ARM=cross or ARM=solo}
OUT=${OUT:-$WORK/ml-decon/m32sim_arms/ckpt_m32xb_$ARM}
[ -x "$PY" ] || { echo "no python at PY=$PY" >&2; exit 1; }
"$PY" -c "import torch; c=torch.cuda.is_available(); print('torch', torch.__version__, 'cuda', c)
raise SystemExit(0 if c or '${ALLOW_CPU:-}' else 'no GPU visible')"
echo "arm $ARM -> $OUT   $(date)"
if [ -n "${SANITY:-}" ]; then "$PY" -u train_crossband.py --arm "$ARM" --out "$OUT" --sanity ${ARGS:-}
else "$PY" -u train_crossband.py --arm "$ARM" --out "$OUT" ${ARGS:-}; fi
echo "FINISHED $(date)"
