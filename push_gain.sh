#!/usr/bin/env bash
# Send the simulated tiles (67 MB) and the pre-retraining test job to Vista. Run it yourself (MFA).
#   ./push_gain.sh       list what would be sent
#   ./push_gain.sh go    send it
set -euo pipefail
cd "$(dirname "$0")"
REMOTE=${REMOTE:-alexwohlberg@vista.tacc.utexas.edu}; RWORK=${RWORK:-/work/11702/alexwohlberg/vista}; ML=${ML_DECON:-/home/alex/noir_ml/global/ml-decon}
DATA=("$ML/./data/m32_simfull_f435w" "$ML/./data/m32_simfull_f555w"); CODE=(gain_sim.slurm run_cmd_fullframe.sh psf_m32sim_f435w.fits psf_m32sim_f555w.fits)
du -shc "${DATA[@]}" "${CODE[@]}"; echo "-> $REMOTE:$RWORK/{ml-decon/data,mycode}"
[ "${1:-}" = go ] || { echo "Nothing sent. Run ./push_gain.sh go"; exit 0; }
S=$(mktemp -u /tmp/vista-XXXXXX); trap 'ssh -S "$S" -O exit "$REMOTE" 2>/dev/null || true' EXIT
ssh -MNf -S "$S" "$REMOTE"      # one connection, one MFA prompt
rsync -avzP --relative -e "ssh -S $S" "${DATA[@]}" "$REMOTE:$RWORK/ml-decon/"
rsync -avP -e "ssh -S $S" "${CODE[@]}" "$REMOTE:$RWORK/mycode/"
