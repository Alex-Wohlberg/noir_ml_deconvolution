#!/usr/bin/env bash
cd "$(dirname "$0")"; ../capped.sh 2 env OMP_NUM_THREADS=1 /opt/conda/miniconda3/envs/py313/bin/python "$@"
