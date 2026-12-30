#!/usr/bin/env bash
# three chains, 5 threads in all; each step can be repeated and continues where it stopped
cd "$(dirname "$0")"; PY=/opt/conda/miniconda3/envs/py313/bin/python; C=../capped.sh
( for s in 1 2; do OMP_NUM_THREADS=2 $C 2 $PY nets.py wide 6000 $s; done ) > nets/wide.log 2>&1 &
( $C 2 $PY nets.py base 6000 2; for s in 1 2; do $C 2 $PY nets.py b3 6000 $s; done ) > nets/one.log 2>&1 &
( cd ../..; N=overnight/2026-12-28_night; OMP_NUM_THREADS=1 $N/../capped.sh 3 $PY $N/frames.py make 111 112 113 114 115 116 117 118; RL_WORKERS=2 OMP_NUM_THREADS=1 $N/../capped.sh 2 $PY $N/frames.py rival 111 112 113 114 115 116 117 118 ) > frames/frames.log 2>&1 &
wait
