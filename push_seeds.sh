#!/usr/bin/env bash
# Send the repeat-seed job script to Vista (the tiles are already there). Run it yourself (MFA).
set -euo pipefail
cd "$(dirname "$0")"
rsync -avP ast_seeds.slurm run_cmd_fullframe.sh "${REMOTE:-alexwohlberg@vista.tacc.utexas.edu}:${RWORK:-/work/11702/alexwohlberg/vista}/mycode/"
