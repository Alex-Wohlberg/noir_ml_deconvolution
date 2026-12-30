#!/usr/bin/env bash
# Send the faster solve to Vista (code only). The planted frames 1-4 and `cross` are already there. Run it yourself (MFA).
#   fast/push_fast.sh       list what would be sent
#   fast/push_fast.sh go    send it
set -euo pipefail
cd "$(dirname "$0")/.."
REMOTE=${REMOTE:-alexwohlberg@vista.tacc.utexas.edu}; RWORK=${RWORK:-/work/11702/alexwohlberg/vista}
CODE=(solve_frame.py cond_sample_npy.py run_cmd_fullframe.sh crossband_eval.slurm admm_diffusion_deconvolve.py model_denoise.py red_pnp_deconvolve.py solver_metrics.py make_band_patches.py
      train_conditional_diffusion.py starfield.py psf_m32_v2_centred.fits psf_m32v_v2_centred.fits fast/bench_gpu.py fast/fast_eval.slurm fast/RULES.md)
du -shc "${CODE[@]}"; echo "-> $REMOTE:$RWORK/mycode"
[ "${1:-}" = go ] || { echo "Nothing sent. Run fast/push_fast.sh go"; exit 0; }
rsync -avP --relative "${CODE[@]}" "$REMOTE:$RWORK/mycode/"
