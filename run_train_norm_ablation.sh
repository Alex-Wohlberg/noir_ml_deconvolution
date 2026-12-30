#!/usr/bin/env bash
# GroupNorm ablation: train the SAME conditional DDPM twice, differing only in
# --norm, so the scale/size defects measured by diag_scale_invariance.py can be
# attributed to the normalization and nothing else.
#
#   ARM=none  ./run_train_norm_ablation.sh    # the experiment
#   ARM=group ./run_train_norm_ablation.sh    # the control (rerun, do not
#                                             # reuse an old checkpoint: it
#                                             # would differ in more than --norm)
#   SANITY=1 ARM=none ./run_train_norm_ablation.sh   # plumbing check, ~minutes
#
# WHY. GroupNorm(8, C) normalizes per-sample over (C/8, H, W). Measured on
# checkpoints_cond_diffusion/best.pt with diag_scale_invariance.py:
#   * a x4 input reaches blocks.0.norm at std ratio 3.743 and leaves it at
#     1.005 -- absolute scale is gone at the FIRST block. The net responds
#     x2.03 to a x4 input; only the residual skip carries any scale at all.
#   * the same patch run alone vs as a quadrant of a 128x128 mosaic differs by
#     3.7% over the central region the 41px receptive field cannot see the seam
#     from, so this fully-convolutional net does not reproduce patch behaviour
#     on a full frame.
# On an UNTRAINED normless net both defects vanish (ratios 3.65-4.37 per layer,
# output x4.20, size difference exactly 0.0000). This run tests whether that
# translates into better photometry once trained.
#
# NEEDS A GPU. Measured here: 8.5 s/step at batch 32 on CPU = 63 min/epoch,
# ~105 h for 100 epochs. Run it on Vista:
#   PYTHON=python DATA_DIR=/path/on/vista/m31bK50 ARM=none \
#       ./run_train_norm_ablation.sh
#
# NOTE there is no --resume in this trainer (19 args, none of them resume), so
# the job must survive to completion in one go. Size the walltime accordingly.
#
# EXPECT the normless arm to optimize slightly slower: at a matched 300-step
# overfit-one-batch budget it reached 0.0927 vs GroupNorm's 0.0851. Do not read
# an early val-loss gap as failure; compare at equal epochs, at the end.
set -euo pipefail

PYTHON="${PYTHON:-/opt/conda/miniconda3/envs/py313/bin/python}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${DATA_DIR:-/home/alex/noir_ml/global/ml-decon/data/m31bK50}"
ARM="${ARM:-none}"
CKPT_DIR="${CKPT_DIR:-$HERE/checkpoints_cond_norm_$ARM}"
EPOCHS="${EPOCHS:-100}"

case "$ARM" in
    none|group) ;;
    *) echo "ARM must be 'none' or 'group' (got '$ARM')" >&2; exit 2 ;;
esac

echo "[arm]  --norm $ARM  ->  $CKPT_DIR"

if [[ "${SANITY:-0}" == "1" ]]; then
    # Plumbing only: memorize one batch, expect fixed-eval < 0.05. A PASS says
    # the arm trains at all, NOT that removing the norm helped.
    exec "$PYTHON" -u "$HERE/train_conditional_diffusion.py" \
        --data-dir "$DATA_DIR" \
        --checkpoint-dir "$CKPT_DIR" \
        --norm "$ARM" \
        --overfit-one-batch --sanity-steps 3000
fi

# Every hyperparameter below is the shipped default. Do not tune them here:
# the whole point is that the two arms differ in --norm and nothing else.
exec "$PYTHON" -u "$HERE/train_conditional_diffusion.py" \
    --data-dir "$DATA_DIR" \
    --checkpoint-dir "$CKPT_DIR" \
    --norm "$ARM" \
    --epochs "$EPOCHS" \
    --batch-size 32 \
    --lr 1e-4 \
    --p-uncond 0.15 \
    --identity-frac 0.15 \
    --low-t-frac 0.25 \
    --seed 1234 \
    --num-workers 4
