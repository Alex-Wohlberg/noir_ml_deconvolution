#!/usr/bin/env bash
cd /home/alex/noir_ml/mycode; export OMP_NUM_THREADS=1
for n in new_1 new_2 base_2 wide_1 wide_2 b3_1 b3_2; do for s in 0 111 112 113 114 115 116 117 118; do echo $s $n; done; done | nice -n 10 xargs -P 5 -L 1 /opt/conda/miniconda3/envs/py313/bin/python overnight/2026-12-28_night/infer.py
