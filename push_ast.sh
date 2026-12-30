#!/usr/bin/env bash
# Send the artificial-star tiles and job script to Vista. Run it yourself (MFA).
#   ./push_ast.sh       list what would be sent
#   ./push_ast.sh go    send it
set -euo pipefail
cd "$(dirname "$0")"
REMOTE=${REMOTE:-alexwohlberg@vista.tacc.utexas.edu}; RWORK=${RWORK:-/work/11702/alexwohlberg/vista}
ML=${ML_DECON:-/home/alex/noir_ml/global/ml-decon}; DATA=()
for s in 1 2 3 4; do for b in f435w f555w; do d=data/m32_fullj_sc_ast${s}_$b; [ -f "$ML/$d/val_observed.npy" ] || { echo "MISSING $ML/$d" >&2; exit 1; }; DATA+=("$ML/./$d"); done; done
CODE=(ast_fullframe.slurm run_cmd_fullframe.sh)
du -shc "${DATA[@]}" "${CODE[@]}"; echo "-> $REMOTE:$RWORK/{ml-decon/data,mycode}"
[ "${1:-}" = go ] || { echo "Nothing sent. Run ./push_ast.sh go"; exit 0; }
# one connection for both transfers, so one MFA prompt
S=$(mktemp -u /tmp/vista-XXXXXX); trap 'ssh -S "$S" -O exit "$REMOTE" 2>/dev/null || true' EXIT
ssh -MNf -S "$S" "$REMOTE"
rsync -avzP --relative -e "ssh -S $S" "${DATA[@]}" "$REMOTE:$RWORK/ml-decon/"
rsync -avP -e "ssh -S $S" "${CODE[@]}" "$REMOTE:$RWORK/mycode/"
