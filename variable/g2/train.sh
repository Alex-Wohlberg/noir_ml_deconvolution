#!/usr/bin/env bash
# the chosen design on G and, as the control, on blind; one thread each; safe to rerun: resumes
cd "$(dirname "$0")"; P="env OMP_NUM_THREADS=1 ../../overnight/capped.sh 3 /opt/conda/miniconda3/envs/py313/bin/python -B g2.py"
for n in G2 blind2; do $P $n $(cat nets/STEPS) 2 passes=1 c=24 sub=0 >> nets/${n}_2.log 2>&1 || echo "FAILED $n" & done; wait; date; echo TRAININGS ENDED
