#!/usr/bin/env bash
# Full m32 benchmark with --sparse-tau 2.0 as the ADMM default.
#
# The tau=2.0 result was measured on 8 patches (admm_floor_sweep.sh). 8 patches
# is enough to see a floor of sigma 0.00072 go to 0.00023, but not enough to
# quote completeness to a point, and the whole case for tau rests on a
# -2.8% real / -57% false trade. So: 128 patches, and both arms rerun on the
# SAME patches so the comparison is paired.
#
# Patches are strided (every 11th) rather than contiguous. The val patches are
# tiled off one frame, so a contiguous block samples one region of M32 and its
# one local crowding regime; the flat/dense split that made the floor visible
# would collapse.
#
# ADMM base and ADMM tau2.0 are the arms. FISTA-L1 is here as the non-learned
# control -- it is the method that wins raw completeness at 49% purity, which
# is exactly the axis tau moves the ADMM along, so it calibrates whether
# tau2.0's purity gain is worth its completeness loss.
set -u
PY=/opt/conda/miniconda3/envs/py313/bin/python
CKPT=/home/alex/noir_ml/global/ml-decon/checkpoints_cond_diffusion_npy_m32/best.pt
DATA=/home/alex/noir_ml/global/ml-decon/data/m32_klong_nosky
EVAL=/home/alex/noir_ml/global/ml-decon/evaluation
PSF=psf_klong_epsf.fits
OUT=full_bench
IDX=$($PY -c "print(','.join(str(5+11*i) for i in range(128)))")
mkdir -p $OUT
echo "$IDX" > $OUT/indices.txt

admm() {
  tag=$1; shift
  [ -f "$OUT/$tag/val_recon.npy" ] && { echo "[cached] $tag"; return; }
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 $PY -u admm_diffusion_deconvolve.py \
      --prior cond --ckpt "$CKPT" --data-dir "$DATA" --split val \
      --indices "$IDX" --psf-file "$PSF" --split-norms \
      --iters 200 --denoise-steps 4 --rho 0.1 --rho-scale 1.05 --lam 0.01 \
      --eta 1.0 --t-min 1 --t-max 75 --renoise \
      --n-show 0 --log-every 200 --no-fits --out-dir "$OUT/$tag" "$@" \
      > "$OUT/$tag.log" 2>&1 \
    && echo "[ok] $tag" || echo "[FAIL] $tag (see $OUT/$tag.log)"
}
export -f admm; export PY CKPT DATA PSF IDX OUT

{ echo "admm_base --sparse-tau 0"; echo "admm_tau2 --sparse-tau 2.0"; } \
  | xargs -P 2 -I{} bash -c 'admm {}'

# FISTA-L1 at the tau that won the earlier m32 comparison.
if [ ! -f "$OUT/l1_fista/val_recon.npy" ]; then
  OMP_NUM_THREADS=8 $PY -u l1_deconvolve.py --data-dir "$DATA" --split val \
      --indices "$IDX" --psf-file "$PSF" --tau 0.0001 --iters 20000 \
      --write-recon --out-dir "$OUT/l1_raw" > "$OUT/l1.log" 2>&1 \
    && { mkdir -p "$OUT/l1_fista"; \
         cp "$OUT"/l1_raw/fista/val_recon.npy "$OUT/l1_fista/"; \
         echo "[ok] l1_fista"; } \
    || echo "[FAIL] l1 (see $OUT/l1.log)"
fi

# ---- our own scoring path (one detection cut for every method) -------------
$PY score_recon.py $OUT/admm_base $OUT/admm_tau2 $OUT/l1_fista \
    --indices "$IDX" --json-out $OUT/score.json 2>&1 | tee $OUT/score.txt

# ---- the mentor's magnitude-binned benchmark + its plots -------------------
# --common-threshold is REQUIRED: without it every method is detected at its
# own sigma, and a method that zeroes its background gets a lower threshold
# and free completeness. That convention error once handed L1 1.57 mag.
PYTHONPATH=/home/alex/noir_ml/mycode $PY $EVAL/photometry_benchmark.py \
    --data-dir "$DATA" --split val --indices "$IDX" --psf-file "$PSF" \
    --common-threshold --nsigma 3 --n-bins 8 \
    --method "ADMM base (tau 0)=$OUT/admm_base/val_recon.npy" \
    --method "ADMM tau 2.0=$OUT/admm_tau2/val_recon.npy" \
    --method "FISTA-L1=$OUT/l1_fista/val_recon.npy" \
    --out-dir $OUT/photom 2>&1 | tee $OUT/photom.txt
