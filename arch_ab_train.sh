#!/usr/bin/env bash
# flat vs unet A/B on m32_sim_f555w -- TRAINING side, run on Vista.
#
# WHAT IS CONTROLLED. Everything except --arch: same data, same epochs, same
# batch size, same lr, same seed per pair, same --norm none. The two archs are
# PARAM-MATCHED by construction (flat channels=64 -> 462k, unet base=16
# ch_mult=1,2,2 -> 498k, 1.08x), so a win cannot be capacity. That matching is
# the default in the trainer; do not pass --channels or --base here or you will
# silently break it.
#
# WHY TWO SEEDS PER ARM, AND THIS IS THE POINT OF THE SCRIPT. This project has
# already measured checkpoint-to-checkpoint drift at ~4.5pp on zero%, and has
# already been fooled once: a denoiser PROVEN to be a functional no-op
# (invariance gap 0.2509 vs 0.2500) shifted bkg0 by -0.770 on 15/16 patches at
# t=3.60 purely through RNG. With one checkpoint per arm you cannot tell an
# architecture effect from that. Two seeds gives a within-arm spread to compare
# the between-arm gap against.
#
# PRE-REGISTERED PREDICTIONS, so the result is falsifiable rather than narrated
# after the fact:
#   1. unet zero% comes in BELOW flat's ~72%. Every unet output pixel is a blend
#      of upsampled features, so exact zeros are unlikely to survive. If unet
#      matches or beats flat on zero%, that is the interesting result.
#   2. unet WINS on the sky leak (currently 13% of each patch's sky at r=0.93).
#      That is the only thing a 41-px receptive field genuinely cannot do and a
#      whole-patch bottleneck can. This is the metric that would justify the
#      arch.
#   3. unet patchwise and whole-frame results DIVERGE. Stride-2 convs are
#      equivariant only to even translations. The flat arch's agreement
#      (fwd_resid 0.1762 patchwise vs 0.1705 global) is a property of that arch.
#
# DO NOT DECIDE ON VAL LOSS. The two archs do not share a loss landscape, and
# the whole session's experience is that val loss does not track photometry.
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-python}
DATA=${DATA:-/home/alex/noir_ml/global/ml-decon/data/m32_sim_f555w}
# 300, not 100: checkpoints_m32_normless -- the checkpoint every good m32/ef
# result came from -- trained 300 and took its best at epoch 249, so the budget
# was genuinely used. Cutting it short would handicap whichever arch converges
# slower, which is exactly the thing under test.
EPOCHS=${EPOCHS:-300}
SEEDS=${SEEDS:-1234 5678}

COMMON=(--data-dir "$DATA" --norm none --epochs "$EPOCHS" --batch-size 32
        --lr 1e-4 --timesteps 1000)

for arch in flat unet; do
  for seed in $SEEDS; do
    out=checkpoints_arch_${arch}_s${seed}
    if [[ -f "$out/best.pt" ]]; then echo "[skip] $out exists"; continue; fi
    echo "=== arch=$arch seed=$seed -> $out"
    $PY train_conditional_diffusion.py "${COMMON[@]}" \
        --arch "$arch" --seed "$seed" --checkpoint-dir "$out"
  done
done

cat <<'EOF'

Done. Pull the four checkpoint dirs back, then score them through the SAME
solver settings (copy them verbatim from ef_norm_compare.sh -- note
--sparse-tau 0 is load-bearing, the flag now defaults to 2.0 and the baseline
runs predate it). Compare within-arm seed spread against the between-arm gap
BEFORE claiming an architecture effect.
EOF
