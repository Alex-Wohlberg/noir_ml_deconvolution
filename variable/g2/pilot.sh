#!/usr/bin/env bash
# the pilot: 4 variants, 500 steps each, two at a time, one thread each
cd "$(dirname "$0")"; P="env OMP_NUM_THREADS=1 ../../overnight/capped.sh 3 /opt/conda/miniconda3/envs/py313/bin/python -B g2.py"; mkdir -p nets
t () { n=$1; shift; $P $n 500 2 "$@" > nets/${n}_2.log 2>&1 || echo "FAILED $n"; }
date; (t G2_two passes=2; t G2_nosub sub=0) & (t G2_along along=1; t G2_one) & wait; date; echo PILOT ENDED
