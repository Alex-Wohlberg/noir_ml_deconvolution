#!/usr/bin/env bash
# Copy the finished runs and the new network from Vista to the laptop. Run it yourself (MFA). Reads from Vista only; never replaces an existing local file.
set -euo pipefail
REMOTE=${REMOTE:-alexwohlberg@vista.tacc.utexas.edu}; W=${RWORK:-/work/11702/alexwohlberg/vista}; R=${RESULTS:-/home/alex/noir_ml/results/cmd_fullframe}
rsync -avP --ignore-existing --prune-empty-dirs --include='cmd_sky2_cross*/' --include='cmd_xb_cross_ast10[1-8]*/' --include='f435w/' --include='f555w/' --include='f435w/val_recon.npy' --include='f555w/val_recon.npy' --exclude='*' "$REMOTE:$W/mycode_sky2/" "$R/"
mkdir -p "$R/ckpt_sky2"; rsync -avP --ignore-existing "$REMOTE:$W/ml-decon/m32sim_arms_sky2/ckpt_m32xb_cross/best.pt" "$R/ckpt_sky2/"
