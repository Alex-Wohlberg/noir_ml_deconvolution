#!/usr/bin/env bash
# Send the short-solver test (3 small files) to Vista, into mycode/overnight/solver. Everything else it needs is already there from the cross runs. Run it yourself (MFA).
#   overnight/solver/push_solver.sh       list what would be sent
#   overnight/solver/push_solver.sh go    send it
#   overnight/solver/push_solver.sh pull  copy the finished results back; never replaces an existing local file
set -euo pipefail
cd "$(dirname "$0")/../.."
REMOTE=${REMOTE:-alexwohlberg@vista.tacc.utexas.edu}; W=${RWORK:-/work/11702/alexwohlberg/vista}; R=${RESULTS:-/home/alex/noir_ml/results/cmd_fullframe}
F=(overnight/solver/solver_quick.slurm overnight/solver/run_cmd_quiet.sh overnight/solver/admm_quiet.py)
case "${1:-}" in
  go)   rsync -avP --relative "${F[@]}" "$REMOTE:$W/mycode/" ;;
  pull) rsync -avP --ignore-existing --prune-empty-dirs --include='cmd_xq25_cross*/' --include='cmd_xs89_cross*/' --include='cmd_xq25p_cross*/' --include='f435w/' --include='f555w/' --include='f435w/val_recon.npy' --include='f555w/val_recon.npy' --exclude='*' "$REMOTE:$W/mycode/" "$R/" ;;
  *)    ls -l "${F[@]}"; echo "-> $REMOTE:$W/mycode/overnight/solver"; echo "Nothing sent. Use: go | pull" ;;
esac
