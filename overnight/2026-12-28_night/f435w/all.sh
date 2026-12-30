#!/usr/bin/env bash
# F435W benchmark: PSF-fitting settings are picked on another field (tune.npz, 4 tiles), then used on the scored field; four solves of the present network
cd "$(dirname "$0")"; PY=/opt/conda/miniconda3/envs/py313/bin/python; export NP=1
one () { FS=${5:-7} $PY psffit.py tune tn_n$1_s$2_$3_$4${5:+_fit$5} $1 $2 $3 $4 0,9,18,27; }
if [ "$1" = tune1 ]; then one 2.5 3.5 global new; one 4 3.5 global new; one 3 3.5 mmm new; one 3 3.5 median new; one 3 3.5 mmm new 5
elif [ "$1" = tune2 ]; then one 3 3.5 global new; one 3 3.5 low new; one 3 3.5 global all; one 3 5 global new; one 3 3.5 mmm all
else for s in "${@:2}"; do [ -f cache/ours_sim_$s.npy ] || NT=2 OMP_NUM_THREADS=2 $PY run_ours.py $s > cache/run_$s.log 2>&1; done; fi
