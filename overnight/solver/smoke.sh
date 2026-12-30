#!/usr/bin/env bash
# end-to-end check of solver_quick.slurm on 3 tiles with a small network, in the scratch folder given as $1
set -euo pipefail
W=$1; M=~/noir_ml/mycode; PY=/opt/conda/miniconda3/envs/py313/bin/python; mkdir -p $W/run/overnight $W/ml/m32sim_arms/ckpt_m32xb_cross; cd $W
ln -sfn ~/noir_ml/global/ml-decon/m32sim_arms/ckpt_m32sim_f555w_small/best.pt ml/m32sim_arms/ckpt_m32xb_cross/best.pt
$PY - <<EOF
import numpy as np, shutil; from pathlib import Path
for b in ("f435w","f555w"):
    s=Path.home()/f"noir_ml/global/ml-decon/data/m32_fullj_sc_{b}"; d=Path("$W/ml/data")/s.name; d.mkdir(parents=True,exist_ok=True)
    for f in s.iterdir(): np.save(d/f.name, np.load(f, mmap_mode="r")[:3]) if f.suffix==".npy" else shutil.copy(f, d)
EOF
for f in $M/*.py $M/psf_m32*_v2_centred.fits; do ln -sfn $f run/; done; ln -sfn $M/overnight/solver run/overnight/solver
module () { :; }; export -f module
cd run; for arm in ${ARMS:-q25 w47}; do OMP_NUM_THREADS=3 WORK=$W ML_DECON=$W/ml PY=$PY SLURM_SUBMIT_DIR=$W/run ALLOW_CPU=1 REP=2 FRAMES=":" NTILES=3 ARM=$arm ITERS=3 bash overnight/solver/solver_quick.slurm; done
ls -d cmd_x*; cat cmd_x*/settings.txt
