#!/usr/bin/env bash
# Send the new-sky retrain to Vista, into its OWN folder (mycode_sky2), so nothing of the present design is touched. Run it yourself (MFA).
#   ./push_retrain.sh            list what would be sent
#   ./push_retrain.sh code       send the code (~10 MB): enough to train
#   KEEP_SHIFT=1 ./push_retrain.sh code    the same, but keep the old filter shift (change only the star list)
#   ./push_retrain.sh frames     send the 8 new planted frames (~530 MB): needed only for the scoring runs
#   ./push_retrain.sh stage DIR  copy the code to a local folder (for testing)
set -euo pipefail
cd "$(dirname "$0")/../.."
REMOTE=${REMOTE:-alexwohlberg@vista.tacc.utexas.edu}; RWORK=${RWORK:-/work/11702/alexwohlberg/vista}
ML=${ML_DECON:-/home/alex/noir_ml/global/ml-decon}; NEW=overnight/sim/new
SKY=overnight/retrain/starfield.py; [ -z "${KEEP_SHIFT:-}" ] || SKY=$NEW/starfield.py
CODE=($SKY overnight/retrain/run_sky2.sh $NEW/m32_starlist_v2.npy train_crossband.py train_crossband.slurm crossband_eval.slurm train_conditional_diffusion.py
      admm_diffusion_deconvolve.py model_denoise.py red_pnp_deconvolve.py cond_sample_npy.py solver_metrics.py make_band_patches.py solve_frame.py run_cmd_fullframe.sh
      psf_m32_v2_centred.fits psf_m32v_v2_centred.fits)
cmp -s psf_m32_v2_centred.fits $NEW/psf_m32_v2_centred.fits && cmp -s psf_m32v_v2_centred.fits $NEW/psf_m32v_v2_centred.fits && cmp -s train_crossband.py $NEW/train_crossband.py || { echo "PSFs or training script differ from the ones the new sky was checked with" >&2; exit 1; }
DATA=(); [ "${1:-}" = stage ] || [ "${1:-}" = code ] || for s in 101 102 103 104 105 106 107 108; do for b in f435w f555w; do d=data/m32_fullj_sc_ast${s}_$b; [ -f "$ML/$d/val_observed.npy" ] || { echo "MISSING $ML/$d" >&2; exit 1; }; DATA+=("$ML/./$d"); done; done
case "${1:-}" in
  code)   rsync -avP "${CODE[@]}" "$REMOTE:$RWORK/mycode_sky2/" ;;
  frames) rsync -avP --relative "${DATA[@]}" "$REMOTE:$RWORK/ml-decon/" ;;
  stage)  mkdir -p "$2"; cp "${CODE[@]}" "$2/" ;;
  *)      du -shc "${CODE[@]}" "${DATA[@]}"; echo "code -> $REMOTE:$RWORK/mycode_sky2    frames -> $REMOTE:$RWORK/ml-decon/data"; echo "Nothing sent. Use: code | frames" ;;
esac
