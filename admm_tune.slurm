#!/usr/bin/env bash
#SBATCH -J admm_tune
#SBATCH -o admm_tune.%j.out
#SBATCH -e admm_tune.%j.err
#SBATCH -p gh                 # Vista GH200 queue -- check `sinfo` for yours
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 04:00:00
#SBATCH -A CHANGEME           # <-- your allocation; `sacctmgr show assoc user=$USER`
#
# Submit:   sbatch admm_tune.slurm
# Interact: idev -p gh -N 1 -n 1 -t 2:00:00   then run admm_tune_sweep.sh by hand
#
# The sweep is resumable (arms with val_recon.npy are skipped), so if this hits
# the walltime just resubmit the identical script -- it picks up where it left off.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

# --- adjust these three to Vista's layout ---------------------------------
module load cuda || true
export PY=${PY:-$WORK/conda/envs/py313/bin/python}
export ML_DECON=${ML_DECON:-$WORK/ml-decon}
# --------------------------------------------------------------------------

export PROFILE=${PROFILE:-f555w}
export BLOCKS=${BLOCKS:-ABC}
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

echo "host=$(hostname)  profile=$PROFILE  blocks=$BLOCKS"
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

./admm_tune_sweep.sh
