#!/usr/bin/env bash
# rest of the pilot: is learning speed the limit? the base network's hidden maps as extra input; a higher learning rate
cd "$(dirname "$0")"; P="env OMP_NUM_THREADS=1 ../../overnight/capped.sh 3 /opt/conda/miniconda3/envs/py313/bin/python -B g2.py"
t () { n=$1; shift; $P $n 500 2 "$@" > nets/${n}_2.log 2>&1 || echo "FAILED $n"; }
date; t G2_feat feat=1 & t G2_fast lr=250 feat=1 & wait; date; echo PILOT ENDED
