#!/usr/bin/env bash
# Three-arm ADMM run: does training-time sky augmentation move the background
# floor END TO END, or only at the denoiser level?
#
# The denoiser-level result is already in (2026-08-29, smoke test on 64 f555
# val patches): skyaug_v2's sky-invariance gap at c=115 flux is 0.087 against
# normless's 0.250 at t=50, a 2.9x reduction, with fidelity on unshifted input
# unchanged (0.4721 vs 0.4706). This script asks the question that actually
# matters, which that test CANNOT answer: whether the reduced leak shows up as
# bkg0 / zero% in a finished reconstruction.
#
# ARMS -- identical solver settings, only --ckpt differs:
#   normless    control, --norm none, no augmentation
#   skyaug_v1   NEGATIVE CONTROL. Its offsets (1e-4..5e-2 flux) were calibrated
#               on m32_klong_nosky, whose beta is 0.0047; f555's beta is 100.15,
#               so the max offset moved z by +0.000039 and the augmentation was
#               a no-op. This arm SHOULD land on top of normless. If it does
#               not, the measurement chain is untrustworthy and the v2 result
#               means nothing -- read this row first.
#   skyaug_v2   treatment, offsets 1.0..115 flux (the field's own per-patch
#               pedestal spread is 114.67)
#
# RUN SETTINGS AND WHY
#   --sparse-tau 0   MANDATORY here, and NOT the script default (2.0). tau
#                    hard-thresholds the background floor away, which is the
#                    exact quantity under test -- leaving it on would score the
#                    threshold instead of the prior.
#   --sky auto       the f555 observed carries a ~283 flux pedestal that the
#                    truth (94.9% exact zeros) does not contain. With --sky 0
#                    the solver must manufacture all of it out of sources,
#                    which swamps the prior-level difference being measured.
#                    Fitted gain/sky on these patches: 0.809 / 282.67, and it
#                    takes the truth's own residual 0.3805 -> 0.2014.
#   --gain 0.809     from that same fit.
#   solver config    the best from the 19-config sweep (rho 0.1, eta 0,
#                    avg-last 10, ns8, t-max 55, iters 200). Tuned on m31bK50,
#                    so not necessarily optimal here -- but it is SHARED by all
#                    three arms, so any mis-tuning is common-mode.
#
# NOT NEEDED: --split-norms. The checkpoints' dataset_norm is byte-identical to
# m32_sim_f555w/norm.json (verified), so there is no encoding seam to bridge.
#
# Usage:  ./admm_f555_skyaug.sh smoke   # 3 iters/arm, validates the command line
#         ./admm_f555_skyaug.sh         # the real run
set -euo pipefail
cd "$(dirname "$0")"

PY=/opt/conda/miniconda3/envs/py313/bin/python
DATA=/home/alex/noir_ml/global/ml-decon/data/m32_sim_f555w
CKDIR=/home/alex/noir_ml/global/ml-decon
PSF=psf_m32sim_f555w.fits
# 16 patches strided across the field. The first 16 stored patches are
# spatially adjacent (stride 32 on a 64px patch = 50% overlap), so they are not
# 16 independent samples of the sky gradient.
IDX=0,31,62,93,124,155,186,217,248,279,310,341,372,403,434,465

if [[ "${1:-}" == "smoke" ]]; then
  OUT=admm_f555_smoke; ITERS=3; TAG="SMOKE (command-line validation only)"
else
  OUT=admm_f555_skyaug; ITERS=200; TAG="full run"
fi

COMMON=(--data-dir "$DATA" --split val --indices "$IDX" --psf-file "$PSF"
        --prior cond --gain 0.809 --sky auto --sparse-tau 0
        --rho 0.1 --rho-scale 1.0 --eta 0.0 --avg-last 10
        --denoise-steps 8 --t-max 55 --lam 0.01 --renoise
        --iters "$ITERS" --no-fits)

echo "=== $TAG -> $OUT/ ==="
for arm in normless:checkpoints_m32_normless \
           skyaug_v1:checkpoints_m32_skyaug \
           skyaug_v2:checkpoints_m32_skyaug_v2; do
  name=${arm%%:*}; ck=${arm##*:}
  echo "--- arm $name ($ck)"
  $PY admm_diffusion_deconvolve.py "${COMMON[@]}" \
      --ckpt "$CKDIR/$ck/best.pt" --out-dir "$OUT/$name"
done

echo
echo "=== scoring ==="
$PY score_recon.py "$OUT"/normless "$OUT"/skyaug_v1 "$OUT"/skyaug_v2 \
    --data-dir "$DATA" --psf-file "$PSF" --indices "$IDX" \
    --gain 0.809 --json-out "$OUT/metrics.json"
echo
echo "Read bkg0 and zero% against the truth's target printed above them."
echo "skyaug_v1 must sit on top of normless; if it does not, stop and fix the"
echo "measurement before reading anything into skyaug_v2."
