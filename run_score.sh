#!/bin/bash
# Graikos score form (backprop through the net) with the UNCONDITIONAL model,
# budget-matched to the --reg none control: 65.3% / 8.1% / max 0.507 / 1.09e-4.
cd /home/alex/noir_ml/mycode || exit 1
PY=/opt/conda/miniconda3/envs/py313/bin/python
printf "%-28s %7s %7s %7s %7s %7s %6s %10s %7s\n" \
       config compl spur max/tru aper flux poserr RMSE time
G="--reg score --iters 1500 --l1-thresh 8e-7"
$PY ablate_run.py score03 $G --prior-frac 0.3
$PY ablate_run.py score01 $G --prior-frac 0.1
echo DONE
