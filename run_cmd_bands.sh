#!/usr/bin/env bash
# Two-band ADMM reconstruction of the M32 HRC field, for the colour-magnitude
# diagram. F435W and F555W are run with settings that are IDENTICAL except for
# the four things that MUST differ (checkpoint, PSF, dataset, sky), because a
# CMD's colour axis is a DIFFERENCE of two magnitudes: any asymmetry between
# the arms lands directly in the colour and cannot be separated from it
# afterwards.
#
# BAND ASSIGNMENT -- measured, not taken from the filenames (2026-09-10).
# Four independent checks, all agreeing:
#
#                        m32b_* (+l160)          m32v_* (+l640, the new files)
#   FITS header          FILTER2 = F435W         FILTER1 = F555W
#                        PHOTPLAM 4311.0 A       PHOTPLAM 5356.0 A
#   PSF core r50         2.246 px                2.884 px
#     nearest sim PSF    psf_m32sim_f435w 2.231  psf_m32sim_f555w 2.888
#   clipped bkg median   191.2 -> f435w norm     364.5 -> f555w norm
#   conditioning z       matches m32_sim_f435w   matches m32_sim_f555w
#
# So the NEW l640 data is the V band and the previously-worked l160 data is
# the B band -- the reverse of how the request was phrased. Note that the old
# `m32_ef_v2_f435w` / `m32_ef_v2_f555w` pair is NOT two bands: both were cut
# from m32b_phase_v2ef.fits with different scale_a (0.674 / 1.450). Using the
# latter as a V band gives colour = B - 1.45*B, a constant. That is why this
# script rebuilds both bands from scratch rather than reusing ef_out/v2_f555w.
#
# SETTINGS AND WHY
#   --denoise-steps 1  one Tweedie step per outer iteration. CLAUDE.md Phase 10:
#                      chain length beyond 4 does nothing (4-step and 20-step
#                      agree to 0.05 pp completeness), and 1 step/iteration is
#                      the best configuration measured, with the LOWEST
#                      spurious rate -- which is exactly what a CMD needs,
#                      since a spurious source in B that chance-matches a
#                      spurious source in V becomes a fake point in the cloud.
#   --iters 400        iterations saturate ~200; 400 at 1 step/iter still costs
#                      less than the old 200x8 and buys margin.
#   --eta 0.0          eta is the photometric-scatter culprit: eta 0 -> 1 costs
#                      +34% scatter for +5 pp completeness ceiling. A CMD is
#                      read as the WIDTH of its sequences, so buy scatter.
#   --t-max 55         the depth dial, and the lowest rung that reaches the
#                      target completeness. t-max 75 costs +17% scatter.
#   --t-min 1          worth +5.6 pp completeness, free. Never leave it at 10.
#   --sparse-tau 0     MANDATORY. The 2.0 default is a magnitude-DEPENDENT
#                      faint-end flux bias, i.e. it would bend the CMD's colour
#                      as a function of brightness -- the one artifact that
#                      would be indistinguishable from real astrophysics.
#   --avg-last 10      the ADMM residuals never converge by construction;
#                      averaging the last iterates is +2.5 pp free. 30 is worse.
#   --rho 0.1          buys the spurious win at no scatter cost.
#   --split-norms      the stored rival is linear flux, the network needs its
#                      own asinh ideal. Both are right only with this flag.
#   --gain 1.0         the background-statistics match already put the observed
#                      into the checkpoint's flux domain with unit gain; see
#                      make_band_patches.py.
#   --sky              per band, = sky_const_for_reference_like_x + the rival's
#                      own clipped background over the region, both from
#                      meta.json. The rival is a full deconvolved IMAGE whose
#                      background still holds M32's diffuse light; our prior
#                      emits a SPARSE field, so that light must sit in the
#                      operator. This reproduces the established B-band value
#                      (95.84 raw counts, = 247.02 in the old f555 units).
#
# Checkpoints are both GroupNorm, which destroys absolute scale
# (noir-ml-groupnorm-destroys-scale). There is no normless F435W checkpoint, so
# the pair is MATCHED rather than individually best: the scale error is then
# largely common-mode and cancels in the colour. Magnitudes carry a zeropoint
# offset; colours should be sound. A normless F435W train is the fix.
#
# Usage:  ./run_cmd_bands.sh smoke   # 3 iters/band, validates the command line
#         ./run_cmd_bands.sh         # the real run, ~36 min/band on CPU
set -euo pipefail
cd "$(dirname "$0")"

PY=/opt/conda/miniconda3/envs/py313/bin/python
ML=/home/alex/noir_ml/global/ml-decon

if [[ "${1:-}" == "smoke" ]]; then
  OUT=cmd_bands_smoke; ITERS=3; TAG="SMOKE (command-line validation only)"
else
  OUT=cmd_bands; ITERS=400; TAG="full run"
fi

COMMON=(--prior cond --split val --indices 0:64 --split-norms
        --gain 1.0 --sparse-tau 0
        --rho 0.1 --rho-scale 1.0 --eta 0.0 --avg-last 10
        --denoise-steps 1 --t-max 55 --t-min 1 --lam 0.01 --renoise
        --iters "$ITERS" --n-show 0)

echo "=== $TAG -> $OUT/ ==="
# band : checkpoint : psf : sky (from that band's meta.json "sky_sparse")
for arm in "f435w:checkpoints_cond_m32sim_f435w:psf_m32_v2_centred.fits:142.786" \
           "f555w:checkpoints_cond_m32sim_f555w:psf_m32v_v2_centred.fits:204.870"; do
  IFS=: read -r band ck psf sky <<<"$arm"
  echo "--- band $band  ckpt=$ck  psf=$psf  sky=$sky"
  $PY admm_diffusion_deconvolve.py "${COMMON[@]}" \
      --ckpt "$ML/$ck/best.pt" \
      --data-dir "$ML/data/m32_band_$band" \
      --psf-file "$psf" --sky "$sky" \
      --out-dir "$OUT/$band"
done

echo
echo "=== done -> $OUT/{f435w,f555w}/val_recon.npy ==="
echo "Reminder: val_ideal.npy is the RIVAL deconvolution, not a truth."
echo "Every flux_ratio/rmse printed above is agreement-with-rival."
