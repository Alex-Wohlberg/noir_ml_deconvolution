#!/usr/bin/env bash
# Train the conditional DDPM on the RAW-target dataset (config_raw.yaml),
# asinh-domain loss. Same trainer as the p100 run -- only the data differs.
#
#   ./run_train_raw.sh              # 15 epochs (the gated short run)
#   EPOCHS=100 ./run_train_raw.sh   # full run
#   SANITY=1 ./run_train_raw.sh     # --overfit-one-batch
#
# Needs a GPU. On Vista:
#   PYTHON=python DATA_DIR=/path/on/vista/m31bK50_raw \
#       EPOCHS=100 ./run_train_raw.sh
#
# Why this exists separately from run_train_linear_p100.sh: that dataset divides
# the target by 1779.92, which put its std at 0.0022 against the forward
# process's eps ~ N(0,1) and produced a model that samples smooth noise. Here
# the target is raw (std 3.93). Keep the two checkpoint dirs distinct -- the
# checkpoints carry their dataset_norm and the solvers refuse a mismatch, but
# only if they are not overwriting each other.
set -euo pipefail

PYTHON="${PYTHON:-/opt/conda/miniconda3/envs/py313/bin/python}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${DATA_DIR:-/home/alex/noir_ml/global/ml-decon/data/m31bK50_raw}"
CKPT_DIR="${CKPT_DIR:-$HERE/checkpoints_cond_diffusion_raw}"
EPOCHS="${EPOCHS:-15}"

if [[ "${SANITY:-0}" == "1" ]]; then
    exec "$PYTHON" -u "$HERE/train_conditional_diffusion_linear.py" \
        --data-dir "$DATA_DIR" \
        --checkpoint-dir "$CKPT_DIR" \
        --overfit-one-batch --sanity-steps 3000
fi

# --stretch-weight: at init the two terms measured eps 1.00 vs stretch 0.14 on
# raw patches (they were 1.00 vs 0.36 at p100), so the asinh term carries ~12%
# of the objective at 1.0. Read the per-epoch "(eps Y stretch Z)" breakdown from
# the first run before deciding whether to raise it; do not guess it up front.
exec "$PYTHON" -u "$HERE/train_conditional_diffusion_linear.py" \
    --data-dir "$DATA_DIR" \
    --checkpoint-dir "$CKPT_DIR" \
    --epochs "$EPOCHS" \
    --batch-size 32 \
    --lr 1e-4 \
    --eps-weight 1.0 \
    --stretch-weight 1.0 \
    --p-uncond 0.15 \
    --identity-frac 0.15 \
    --low-t-frac 0.25 \
    --num-workers 4
