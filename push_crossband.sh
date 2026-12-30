#!/usr/bin/env bash
# Send the two-band training and test code to Vista (code only, ~2 MB). Run it yourself (MFA).
#   ./push_crossband.sh       list what would be sent
#   ./push_crossband.sh go    send it
set -euo pipefail
cd "$(dirname "$0")"
REMOTE=${REMOTE:-alexwohlberg@vista.tacc.utexas.edu}; RWORK=${RWORK:-/work/11702/alexwohlberg/vista}
CODE=(train_crossband.py starfield.py m32_starlist.npy train_crossband.slurm crossband_eval.slurm train_conditional_diffusion.py
      admm_diffusion_deconvolve.py model_denoise.py red_pnp_deconvolve.py cond_sample_npy.py solver_metrics.py make_band_patches.py solve_frame.py run_cmd_fullframe.sh
      psf_m32_v2_centred.fits psf_m32v_v2_centred.fits)
du -shc "${CODE[@]}"; echo "-> $REMOTE:$RWORK/mycode"
[ "${1:-}" = go ] || { echo "Nothing sent. Run ./push_crossband.sh go"; exit 0; }
rsync -avP "${CODE[@]}" "$REMOTE:$RWORK/mycode/"
