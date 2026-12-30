#!/usr/bin/env bash
# The new-sky retrain on Vista. Run it inside $WORK/mycode_sky2. It submits jobs; everything new goes to new names.
#   ./run_sky2.sh sanity    in an idev session: memorise one batch, a few minutes, saves nothing
#   ./run_sky2.sh train     3.5 h
#   ./run_sky2.sh stage1    after training: two runs per network on the 8 new frames, 2 jobs of about 4 h
#   ./run_sky2.sh stage2    only if stage 1 does not reject: the other two runs, 2 jobs of about 4 h
# The same line again continues a job that was cut off; never submit it twice while the first job is still queued or running. DRY=1 only prints.
set -euo pipefail
cd "$(dirname "$0")"; : "${WORK:?}"
OLD=$WORK/ml-decon/m32sim_arms; NEW=$WORK/ml-decon/m32sim_arms_sky2; CK=$NEW/ckpt_m32xb_cross; PY=${PY:-$WORK/ml-decon/.venv/bin/python}
grep -q m32_starlist_v2 starfield.py && grep -qE '^OFFSET = \((0\., 0\.|-\.046, \.122)\)' starfield.py && [ -f m32_starlist_v2.npy ] || { echo "this folder does not hold the new sky; push again" >&2; exit 1; }
echo "new sky, filter shift $(grep "^OFFSET" starfield.py | cut -d"#" -f1)"
F=""; for s in 101 102 103 104 105 106 107 108; do F="$F cross:_ast$s"; done
go () { echo "+ $*"; [ -n "${DRY:-}" ] || "$@"; }
step () { "$PY" -c "import torch,sys;print(torch.load(sys.argv[1],map_location='cpu',weights_only=False)['step'])" "$1"; }
evals () { for f in $F; do for b in f435w f555w; do [ -f "$WORK/ml-decon/data/m32_fullj_sc${f#*:}_$b/val_observed.npy" ] || { echo "planted frame ${f#*:} is not here: run push_retrain.sh frames on the laptop" >&2; exit 1; }; done; done
  [ -f "$CK/last.pt" ] && [ "$(step "$CK/last.pt")" = 110000 ] || { echo "the new network is not finished" >&2; exit 1; }
  ! cmp -s "$CK/best.pt" "$OLD/ckpt_m32xb_cross/best.pt" || { echo "new and old network are the same file" >&2; exit 1; }
  go sbatch -J sky2new -t 06:00:00 --export="ALL,SEEDS=$1,CKDIR=$NEW,PREFIX=cmd_sky2,RUNS=cross:$F" crossband_eval.slurm
  go sbatch -J sky2old -t 06:00:00 --export="ALL,SEEDS=$1,CKDIR=$OLD,PREFIX=cmd_xb,RUNS=${F# }" crossband_eval.slurm; }
case "${1:-}" in
  sanity) go env SLURM_SUBMIT_DIR="$PWD" ARM=cross SANITY=1 OUT="$CK" bash train_crossband.slurm ;;
  train)  if [ -f "$CK/last.pt" ]; then [ "$(step "$CK/last.pt")" -lt 110000 ] || { echo "$CK already holds a finished network; nothing submitted" >&2; exit 1; }
          elif [ -f "$CK/best.pt" ]; then echo "$CK holds a network but no last.pt; nothing submitted" >&2; exit 1; fi
          go sbatch -J sky2 -t 06:00:00 --export="ALL,ARM=cross,OUT=$CK" train_crossband.slurm ;;
  stage1) evals "10 11" ;;
  stage2) evals "first 12" ;;
  *) sed -n 2,8p "$0" ;;
esac
