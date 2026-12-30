#!/usr/bin/env bash
cd "$(dirname "$0")"; export WORKERS=2 OMP_NUM_THREADS=1; P="../../overnight/capped.sh 3 /opt/conda/miniconda3/envs/py313/bin/python -B"
while ! grep -q READY prepare.log; do sleep 5; done
$P final.py check > check.txt 2>&1; date >> check.txt
( time $P final.py rehearse ) > rehearse.txt 2>&1; date >> rehearse.txt
