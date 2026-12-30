#!/bin/bash
# C_wide over 256 m31bK50 val patches, to support a WIDER magnitude axis.
#
# WHY CHUNKED. admm_diffusion_deconvolve.py has no batching -- it holds the
# whole patch stack in memory for every model call. 16 patches peaked at ~800 MB
# RSS, so 256 in one go would want ~13 GB against the ~2 GB free on this box and
# would OOM partway through a 16-hour run. Chunks of 16 reproduce the proven
# footprint exactly.
#
# CHUNKING IS SAFE HERE: the x-update is a per-patch FFT solve, the denoiser
# runs per-patch over the batch dimension, and the normalization comes from the
# checkpoint's dataset_norm (global, not batch-derived). No statistic couples
# patches, so 16 runs of 16 equal one run of 256.
#
# Settings are C_tuned's verbatim -- the arm that measured 82.6% completeness /
# 86.8% purity -- with only --indices and --out-dir changed.
#
# Resumable: a chunk with a val_recon.npy already present is skipped.
set -u
PY=/opt/conda/miniconda3/envs/py313/bin/python
CK=/home/alex/noir_ml/global/ml-decon/m31bK50_arms/ckpt_m31bK50_C_wide/best.pt
DATA=/home/alex/noir_ml/global/ml-decon/data/m31bK50
OUT=admm_m31bK50_C_wide_256
mkdir -p $OUT

for lo in $(seq 0 16 240); do
    hi=$((lo + 16))
    sub=$OUT/chunk_$(printf %03d "$lo")
    if [ -f "$sub/val_recon.npy" ]; then
        echo "[skip] $sub already done"
        continue
    fi
    echo "[run ] patches $lo:$hi -> $sub  ($(date +%H:%M))"
    $PY -u admm_diffusion_deconvolve.py \
        --ckpt $CK --prior cond \
        --data-dir $DATA --split val --indices ${lo}:${hi} \
        --psf-file psf_50_true.fits \
        --iters 1000 --denoise-steps 1 --rho 0.05 --rho-scale 1.01 --lam 0.01 \
        --eta 1.0 --t-max 80 --t-min 5 --renoise --avg-last 2 --sparse-tau 0 \
        --n-show 0 --log-every 500 --seed 0 \
        --out-dir "$sub" > "$sub.log" 2>&1
    echo "       exit $?  ($(date +%H:%M))"
done

echo "[cat ] concatenating chunks"
$PY - <<'EOF'
import glob, numpy as np
parts = sorted(glob.glob("admm_m31bK50_C_wide_256/chunk_*/val_recon.npy"))
arrs = [np.load(p) for p in parts]
out = np.concatenate(arrs, axis=0)
np.save("admm_m31bK50_C_wide_256/val_recon.npy", out)
print(f"  {len(parts)} chunks -> {out.shape} {out.dtype}")
EOF
echo "ALL DONE"
