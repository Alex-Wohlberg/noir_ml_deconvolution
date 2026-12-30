#!/usr/bin/env bash
# Send the pilot frame (test frame 91, ~66 MB) to Vista. Data only: the job scripts there are already the right ones. Run it yourself (MFA).
#   ./push_pilot.sh       list what would be sent
#   ./push_pilot.sh go    send it
#   ./push_pilot.sh pull  copy the two finished results back; never replaces an existing local file
set -euo pipefail
REMOTE=${REMOTE:-alexwohlberg@vista.tacc.utexas.edu}; RWORK=${RWORK:-/work/11702/alexwohlberg/vista}
ML=${ML_DECON:-/home/alex/noir_ml/global/ml-decon}; DATA=()
if [ "${1:-}" = pull ]; then R=${RESULTS:-/home/alex/noir_ml/results/cmd_fullframe}; rsync -avP --ignore-existing --prune-empty-dirs --include='cmd_xb_cross_ast91_s0/' --include='cmd_xb_solo_ast91_s0/' --include='f435w/' --include='f555w/' --include='f435w/val_recon.npy' --include='f555w/val_recon.npy' --exclude='*' "$REMOTE:$RWORK/mycode/" "$R/"; exit 0; fi
for b in f435w f555w; do d=data/m32_fullj_sc_ast91_$b; [ -f "$ML/$d/val_observed.npy" ] || { echo "MISSING $ML/$d" >&2; exit 1; }; DATA+=("$ML/./$d"); done
du -shc "${DATA[@]}"; echo "-> $REMOTE:$RWORK/ml-decon/data"
[ "${1:-}" = go ] || { echo "Nothing sent. Run ./push_pilot.sh go"; exit 0; }
rsync -avP --relative "${DATA[@]}" "$REMOTE:$RWORK/ml-decon/"
