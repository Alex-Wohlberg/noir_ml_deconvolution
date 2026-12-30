#!/usr/bin/env bash
# Train the conditional DDPM on the ef/l160 pair — the m32 dataset whose IDEAL
# contains the diffuse light.
#
# Every hyperparameter below is copied from the args stored in
# checkpoints_cond_diffusion_npy_m32/best.pt, so this run differs from the
# current m32 model in the DATASET AND NOTHING ELSE. That is the point: it is
# the controlled test of whether the fabricated sparse background comes from
# training against a 95.6%-zero catalogue ideal.
#
# What to look for afterwards, in order:
#   1. background occupancy of the reconstruction. The current model emits 9517
#      isolated 3-sigma peaks per 512^2 region, ~240x the white-noise
#      expectation, with a nearly white background (lag1 +0.07). If the sparse
#      ideal is the cause, that count should collapse.
#   2. the +0.5..1.0 mag flux bias against l160 (we come out systematically
#      fainter). Expected to shrink, since the target now carries the flux the
#      catalogue omitted.
#   3. completeness vs the Olsen+2003 crowding prediction. The current model
#      already tracks the 1.5 px-beam curve to ~2pp down to mag 2, so there is
#      little headroom there -- do not expect this to move, and be suspicious
#      if it jumps.
#
# CAVEAT, unavoidable with this pair: l160 is a Richardson-Lucy output, not a
# truth. A model trained on it learns LR's ~2 px background speckle too. Read a
# good score here as "reproduces LR", not as "accurate".
#
# Usage on Vista (SLURM), after the dataset is generated there:
#   PYTHON=python \
#   DATA_DIR=/work/11702/alexwohlberg/vista/ml-decon/data/m32_ef_l160_train \
#   CKPT_DIR=/scratch/11702/alexwohlberg/checkpoints_cond_ef_l160 \
#   EPOCHS=300 ./run_train_ef_l160.sh
#
# Locally (CPU) only as a plumbing check:
#   SANITY=1 ./run_train_ef_l160.sh
set -euo pipefail

PYTHON="${PYTHON:-/opt/conda/miniconda3/envs/py313/bin/python}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${DATA_DIR:-/home/alex/noir_ml/global/ml-decon/data/m32_ef_l160_train}"
CKPT_DIR="${CKPT_DIR:-$HERE/checkpoints_cond_ef_l160}"
EPOCHS="${EPOCHS:-300}"
BATCH="${BATCH:-64}"
WORKERS="${WORKERS:-16}"

if [[ ! -f "$DATA_DIR/train_observed.npy" ]]; then
    echo "no dataset at $DATA_DIR -- generate it first:" >&2
    echo "  python -m dataset.gen_data config/m32_ef_l160.yaml" >&2
    exit 1
fi

if [[ "${SANITY:-0}" == "1" ]]; then
    # Memorize one batch. This checks plumbing only: it says the loss can be
    # driven down, not that the model learned the field.
    exec "$PYTHON" -u "$HERE/train_conditional_diffusion.py" \
        --data-dir "$DATA_DIR" \
        --checkpoint-dir "$CKPT_DIR" \
        --overfit-one-batch --sanity-steps 3000
fi

exec "$PYTHON" -u "$HERE/train_conditional_diffusion.py" \
    --data-dir "$DATA_DIR" \
    --checkpoint-dir "$CKPT_DIR" \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH" \
    --lr 1e-4 \
    --timesteps 1000 \
    --channels 64 \
    --p-uncond 0.15 \
    --identity-frac 0.15 \
    --identity-t-max 100 \
    --low-t-frac 0.25 \
    --low-t-max 100 \
    --seed 1234 \
    --num-workers "$WORKERS"
