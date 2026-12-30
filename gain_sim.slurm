#!/usr/bin/env bash
#SBATCH -J gain_sim
#SBATCH -o gain_sim.%j.out
#SBATCH -e gain_sim.%j.err
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 02:30:00
#SBATCH -A AST24021
#
# Two tests to run before any retraining. 7 solves x 13.5 min = 1.6 h.
#  sim   our solver on the whole SIMULATED frame, with the simulation's true gain
#        (cmd_sim_gfit) and with the gain 1.0 used on the real frames (cmd_sim_g1).
#        Scored by sim_score.py: does our model beat the rival where it was trained?
#  gain  the clean + 4 artificial-star frames with the simulation's gain and the
#        matching sky, same seeds as cmd_bands_full_joint_sc*, so the difference
#        from those runs is the gain alone. Scored by ast_score.py.
# RESUMABLE: resubmit the same script if killed.
#
# Submit:  sbatch gain_sim.slurm        (PARTS="sim" or PARTS="gain" for one half)
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load cuda || true
export PY=${PY:-$WORK/ml-decon/.venv/bin/python} ML_DECON=${ML_DECON:-$WORK/ml-decon}
export PRIOR=joint SCALE435=0.745 SCALE555=0.9224 ITERS=${ITERS:-450} CHUNK=${CHUNK:-32}
PARTS=${PARTS:-"sim gain"}; FRAMES=${FRAMES:-"clean 1 2 3 4"}
CK=${CK:-$ML_DECON/m32sim_arms/ckpt_m32sim_twoband_common/best.pt}
G435=0.8706 G555=0.8283 S435=171.10 S555=278.91     # simulation: truth image * PSF vs observed (sim_make.py)
tag () { [ "$1" = clean ] && echo _sc || echo "_sc_ast$1"; }

# check everything before using GPU time
[ -x "$PY" ] || { echo "no python at PY=$PY" >&2; exit 1; }
[ -f "$CK" ] || { echo "missing checkpoint $CK" >&2; exit 1; }
grep -q SKYADD435 run_cmd_fullframe.sh || { echo "run_cmd_fullframe.sh here is an old version without the gain option; push it again" >&2; exit 1; }
for b in f435w f555w; do
  [ -f "$ML_DECON/data/m32_simfull_$b/val_observed.npy" ] && [ -f "psf_m32sim_$b.fits" ] || { echo "missing simulated tiles or PSF for $b" >&2; exit 1; }
  for f in $FRAMES; do d=$ML_DECON/data/m32_fullj$(tag "$f")_$b; [ -f "$d/val_observed.npy" ] || { echo "missing dataset: $d" >&2; exit 1; }; done
done
"$PY" -c "import torch; c=torch.cuda.is_available(); print('torch', torch.__version__, 'cuda', c)
raise SystemExit(0 if c or '${ALLOW_CPU:-}' else 'no GPU visible')"

sim () {   # out-dir gain435 gain555 sky435 sky555
  for x in "f435w $2 $4" "f555w $3 $5"; do
    read -r b g sky <<<"$x"; D=$ML_DECON/data/m32_simfull_$b; mkdir -p "$1/$b"; N=${SIM_N:-256}
    for (( s=0; s<N; s+=CHUNK )); do
      e=$(( s+CHUNK > N ? N : s+CHUNK )); O=$1/$b/chunk_$(printf '%04d' "$s"); [ -f "$O/val_recon.npy" ] && { echo "  $O done, skipping"; continue; }
      echo "  $O  gain $g sky $sky   $(date +%T)"
      "$PY" -u admm_diffusion_deconvolve.py --prior cond --split val --indices "$s:$e" --split-norms --gain "$g" --sky "$sky" --sparse-tau 0 \
        --rho 0.1 --rho-scale 1.05 --eta 0.0 --renoise --denoise-steps 4 --t-max 188 --t-min 1 --lam 0.01 --seed 0 \
        --iters "$ITERS" --n-show 0 --no-fits --log-every 100 --ckpt "$CK" --data-dir "$D" --psf-file "psf_m32sim_$b.fits" \
        --out-dir "$O" > "$O.log" 2>&1 || { echo "FAILED, see $O.log" >&2; exit 1; }
    done
    "$PY" -c "import sys,numpy as np; from pathlib import Path; d=Path(sys.argv[1]); r=np.concatenate([np.load(p) for p in sorted(d.glob('chunk_*/val_recon.npy'))]); np.save(d/'val_recon.npy',r); print('  merged',r.shape)" "$1/$b"
  done
}
for part in $PARTS; do case $part in
  sim)  echo "##### simulated frame"; sim cmd_sim_gfit $G435 $G555 $S435 $S555
        sim cmd_sim_g1 1.0 1.0 150.10 246.91 ;;     # sky low by the same 21 / 32 as on the real frames
  gain) for f in $FRAMES; do
          # sky offsets: refitted minus used, median over the eight strips (gain_conflict.py)
          export GAIN435=$G435 GAIN555=$G555 SKYADD435=21 SKYADD555=32
          export TAG=$(tag "$f"); [ "$f" = clean ] && SEED=0 || SEED=$((f-1)); export SEED OUT=cmd_gain_joint$TAG
          echo "##### real frame $f, seed $SEED   $(date +%T)"
          ./run_cmd_fullframe.sh; ./run_cmd_fullframe.sh data; ./run_cmd_fullframe.sh solve
        done ;;
esac; done
echo "ALL DONE $(date +%T)"
