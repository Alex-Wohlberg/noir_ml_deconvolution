#!/usr/bin/env bash
#SBATCH -J xb_eval
#SBATCH -o xb_eval.%j.out
#SBATCH -e xb_eval.%j.err
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 05:00:00
#SBATCH -A AST24021
#
# Runs the trained arms on the REAL frame and on the four artificial-star
# frames, with the same solver settings as cmd_bands_full_joint_sc, so the
# network is the only difference. "wrong" is the cross arm fed the other band
# from a different part of the sky: any gain that survives it is not real.
# RESUMABLE: resubmit the same line. 12 frames, ~13.5 min each = ~2.7 h.
#
#   sbatch crossband_eval.slurm            (after both trainings are finished)
#
# Repeat runs with new random seeds, for averaging (ast_score.py --ours-seeds 10,11,12).
# One seed is finished on every frame before the next starts. 15 frames = ~3.4 h:
#   sbatch --export=ALL,SEEDS="10 11 12",RUNS="cross: cross:_ast1 cross:_ast2 cross:_ast3 cross:_ast4" crossband_eval.slurm
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
module load cuda || true
export PY=${PY:-$WORK/ml-decon/.venv/bin/python} ML_DECON=${ML_DECON:-$WORK/ml-decon}
export PRIOR=joint SCALE435=0.745 SCALE555=0.9224 ITERS=${ITERS:-450} CHUNK=${CHUNK:-32} CROSS=1
RUNS=${RUNS:-"cross: cross:_ast1 cross:_ast2 cross:_ast3 cross:_ast4 solo: solo:_ast1 solo:_ast2 solo:_ast3 solo:_ast4 wrong: wrong:_ast1"}
CKDIR=${CKDIR:-$ML_DECON/m32sim_arms}; PREFIX=${PREFIX:-cmd_xb}

# check everything before using GPU time
grep -q CROSS_ROLL run_cmd_fullframe.sh && grep -q cross-data-dir admm_diffusion_deconvolve.py || { echo "old solver scripts here; push again" >&2; exit 1; }
for r in $RUNS; do
  a=${r%%:*}; [ "$a" = wrong ] && a=cross
  [ -f "$CKDIR/ckpt_m32xb_$a/best.pt" ] || { echo "missing checkpoint: $CKDIR/ckpt_m32xb_$a/best.pt" >&2; exit 1; }
  for b in f435w f555w; do [ -f "$ML_DECON/data/m32_fullj_sc${r#*:}_$b/val_observed.npy" ] || { echo "missing dataset m32_fullj_sc${r#*:}_$b" >&2; exit 1; }; done
done
"$PY" -c "import torch; c=torch.cuda.is_available(); print('torch', torch.__version__, 'cuda', c)
raise SystemExit(0 if c or '${ALLOW_CPU:-}' else 'no GPU visible')"

for q in ${SEEDS:-first}; do for r in $RUNS; do
  a=${r%%:*}; f=${r#*:}; export CROSS_ROLL=0 CK_JOINT=$CKDIR/ckpt_m32xb_$a/best.pt
  [ "$a" = wrong ] && export CROSS_ROLL=37 CK_JOINT=$CKDIR/ckpt_m32xb_cross/best.pt
  s=${f#_ast}; export TAG=_sc$f SEED=$(( ${s:-1} - 1 )) OUT=${PREFIX}_$a$f
  [ "$q" = first ] || export SEED=$q OUT=${PREFIX}_$a${f}_s$q
  echo "##### $a ${f:-clean frame} seed $SEED   $(date +%T)"
  ./run_cmd_fullframe.sh data      # refuses if the dataset's input scale is wrong
  ./run_cmd_fullframe.sh solve
done; done
echo "ALL DONE $(date +%T)"
