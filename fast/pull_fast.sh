#!/usr/bin/env bash
# Copy the finished 145-iteration runs of fast_eval.slurm back; never replaces a local file. Run it yourself (MFA).
set -euo pipefail
R=${RESULTS:-/home/alex/noir_ml/results/cmd_fullframe}
rsync -avP --ignore-existing --prune-empty-dirs --include='cmd_x145_cross*/' --include='f435w/' --include='f555w/' --include='f435w/val_recon.npy' --include='f555w/val_recon.npy' --exclude='*' "${REMOTE:-alexwohlberg@vista.tacc.utexas.edu}:${RWORK:-/work/11702/alexwohlberg/vista}/mycode/" "$R/"
