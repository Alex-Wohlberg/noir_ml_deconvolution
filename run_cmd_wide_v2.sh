#!/usr/bin/env bash
# Second pass of the shared-wide-prior two-band run. TWO changes from
# run_cmd_wide_shared.sh, each diagnosed rather than guessed:
#
# 1. ITERATIONS 150 -> 450. The first pass was NOT converged. Over its last 30
#    iterations concentration was still rising +2.0% (F435W) and +2.9% (F555W)
#    while the data residual sat flat (0.207 -> 0.207, 0.211 -> 0.195) -- i.e.
#    the prior was still sharpening and the data term was not resisting. That
#    is the signature of a run stopped early, not one at its fixed point.
#
# 2. SKY, from the rival-derived value to a SELF-CONSISTENT one:
#        F435W  247.466 -> 256.87
#        F555W  205.320 -> 231.12
#    computed as clipped_median(observed - PSF * x) on the first pass's own
#    reconstruction. This uses ONLY the observed frame and our own x, so it
#    removes the last dependence on the rival deconvolution -- the old value
#    came from fitting observed against l160/l640 and taking the reference's
#    own background.
#
#    THIS IS AN INDEPENDENCE FIX, NOT A QUALITY FIX, and the distinction was
#    measured. Sweeping the assumed sky against the finished reconstruction:
#
#        F435W  used 247.5 -> 0.1917 | optimum 250.0 -> 0.1915
#        F555W  used 205.3 -> 0.1608 | optimum 220.0 -> 0.1588
#
#    so the rival-derived value was already within 0.2% / 1.2% of optimal and
#    there is no quality headroom here. Do NOT be tempted by a "rival-free"
#    sky taken from a median filter of the observed frame (377-389): that
#    includes unresolved-star light which belongs in PSF*x, and it roughly
#    DOUBLES the residual (0.346 / 0.325). The self-consistent estimate is the
#    rival-free route that actually works.
#
# Everything else is deliberately unchanged from the first pass so the two are
# comparable: same prior (ckpt_m32sim_f555w_wide, shared across both bands),
# same 128-px datasets, same PSFs, rho 0.1 flat, eta 0, t 55->1, avg-last 10,
# renoise, sparse-tau 0, one Tweedie step per outer iteration.
#
# Runs the two bands in PARALLEL with 4 threads each: the box has 8 cores and
# ~7 GB free, each band peaked near 1 GB, and sublinear thread scaling means
# 2x4 finishes sooner than 2 sequential 8-thread runs.
set -euo pipefail
cd "$(dirname "$0")"

PY=/opt/conda/miniconda3/envs/py313/bin/python
ML=/home/alex/noir_ml/global/ml-decon
CK=$ML/m32sim_arms/ckpt_m32sim_f555w_wide/best.pt
OUT=${OUT:-cmd_bands_wide_v2}
ITERS=${ITERS:-450}

COMMON=(--prior cond --split val --indices 0:16 --split-norms
        --gain 1.0 --sparse-tau 0
        --rho 0.1 --rho-scale 1.0 --eta 0.0 --avg-last 10
        --denoise-steps 1 --t-max 55 --t-min 1 --lam 0.01 --renoise
        --iters "$ITERS" --n-show 0 --log-every 25)

mkdir -p "$OUT"
echo "=== shared wide prior, $ITERS iters, self-consistent sky -> $OUT/ ==="
pids=()
for arm in "f435w:psf_m32_v2_centred.fits:256.87" \
           "f555w:psf_m32v_v2_centred.fits:231.12"; do
  IFS=: read -r band psf sky <<<"$arm"
  echo "--- launching $band  psf=$psf  sky=$sky"
  OMP_NUM_THREADS=${THREADS:-4} MKL_NUM_THREADS=${THREADS:-4} \
  OPENBLAS_NUM_THREADS=${THREADS:-4} \
  $PY -u admm_diffusion_deconvolve.py "${COMMON[@]}" \
      --ckpt "$CK" \
      --data-dir "$ML/data/m32_wide_$band" \
      --psf-file "$psf" --sky "$sky" \
      --out-dir "$OUT/$band" > "$OUT/$band.log" 2>&1 &
  pids+=($!)
done

fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
[ "$fail" -eq 0 ] || { echo "A BAND FAILED -- check $OUT/*.log" >&2; exit 1; }

echo
echo "=== done -> $OUT/{f435w,f555w}/val_recon.npy ==="
echo "Compare against the 150-iteration pass with:"
echo "  python cmd_forced.py --run-dir $OUT --data-prefix m32_wide --min-dchi2 470 --out-dir cmd_out_v2_snr470"
echo "  python cmd_compare_arms.py --a cmd_out_wide --b <new cross-match out-dir>"
