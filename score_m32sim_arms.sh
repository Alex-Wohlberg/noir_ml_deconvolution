#!/bin/bash
# Score the four m32-sim arms produced by run_m32sim_arms.sh.
#
# THE COLUMNS THAT DECIDE THIS, in the order they should be read:
#
#  1. real / false counts, NOT completeness. On m32 the standing purity is
#     50-70%, and a "+5 pp completeness" arm has twice bought it with several
#     hundred extra false sources. photometry_benchmark runs every arm at the
#     TRUTH's threshold (--common-threshold, the default) so no arm can award
#     itself a deeper cut off its own collapsed background sigma.
#  2. LF total ratio against the truth. Over-fragmentation -- splitting one
#     source into several fainter ones -- is the standing open problem on this
#     field and shows up here and nowhere else.
#  3. data residual, MATCHED against the truth's own 0.1423 (measured on these
#     4 patches at gain 0.824 / sky 275, the operator the solve used). Landing
#     BELOW it means fitting model error, not doing better.
#  4. floor / zero%, matched against the truth's 94.50%. Also a match target.
#     This is the column where the sky-aug arm W should separate from N if
#     augmentation did anything -- and the prediction on record is that it
#     will NOT, because this simulation's per-patch pedestal spread is 1.34x,
#     versus the 250x of the real Klong field the leak was measured on.
#  5. concentration and per-bin photometric bias last, and read scatter only
#     at MATCHED completeness, since it is scored over matched detections only.
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-/opt/conda/miniconda3/envs/py313/bin/python}
DATA=/home/alex/noir_ml/global/ml-decon/data/m32_sim_f555w_p128
PSF=psf_m32sim_f555w.fits
IDX=0:4
OUT=${OUT:-m32sim_arms_score}
mkdir -p "$OUT"

# --gain 0.824 so the structural table's flux ratio means what the solve meant.
echo "=== structural metrics (score_recon) ==="
$PY score_recon.py admm_m32sim_base admm_m32sim_S admm_m32sim_N admm_m32sim_W \
    --data-dir "$DATA" --psf-file "$PSF" --indices "$IDX" --split val \
    --gain 0.824 --json-out "$OUT/score_recon.json" 2>&1 | tee "$OUT/score_recon.txt"

echo
echo "=== photometry, magnitude-binned, all arms at the TRUTH's threshold ==="
$PY photometry_benchmark.py \
    --method "base (0.46M, 64px-trained)=admm_m32sim_base/val_recon.npy" \
    --method "S (0.46M, 128px)=admm_m32sim_S/val_recon.npy" \
    --method "N (4.23M wide, no aug)=admm_m32sim_N/val_recon.npy" \
    --method "W (4.23M wide, sky-aug)=admm_m32sim_W/val_recon.npy" \
    --data-dir "$DATA" --split val --indices "$IDX" --psf-file "$PSF" \
    --out-dir "$OUT/photom" 2>&1 | tee "$OUT/photom.txt"

echo
echo "=== luminosity function + crowding ==="
$PY lumfunc_crowding_compare.py \
    --method "base=admm_m32sim_base/val_recon.npy" \
    --method "S=admm_m32sim_S/val_recon.npy" \
    --method "N=admm_m32sim_N/val_recon.npy" \
    --method "W=admm_m32sim_W/val_recon.npy" \
    --data-dir "$DATA" --split val --indices "$IDX" --psf "$PSF" \
    --with-observed --out-dir "$OUT/lumfunc" 2>&1 | tee "$OUT/lumfunc.txt"

echo
echo "wrote $OUT/"
