#!/usr/bin/env bash
# The five trainings of RULES.md on the laptop, four at a time, one thread and 2 GB each. Safe to rerun: each resumes.
cd "$(dirname "$0")"; P=/opt/conda/miniconda3/envs/py313/bin/python; mkdir -p nets
t () { OMP_NUM_THREADS=1 ../overnight/capped.sh 2 $P -B net.py "$@" >> "nets/$1_$3.log" 2>&1 || echo "FAILED $*"; }
t G 12000 1 & t blind 12000 1 & t P 12000 1 & (t s075 6000 1; t s130 6000 1) & wait; echo ALL TRAININGS ENDED
