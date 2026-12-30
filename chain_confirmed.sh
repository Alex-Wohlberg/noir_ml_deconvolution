#!/usr/bin/env bash
# Wait for the ef200x4 arm, then run c1000x1 -- the two configs named as
# known-good. Sequential, not concurrent: 4 solver processes would thrash 8
# cores that Zoom is already using 3 of.
set -uo pipefail
cd "$(dirname "$0")"
while pgrep -f "out-dir cmd_bands_ef200x4" >/dev/null 2>&1; do sleep 60; done
echo "[chain] ef200x4 finished $(date +%H:%M) -- starting c1000x1"
PROFILE=c1000x1 THREADS=3 ./run_cmd_confirmed.sh
echo "[chain] c1000x1 finished $(date +%H:%M)"
