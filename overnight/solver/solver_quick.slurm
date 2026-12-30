#!/usr/bin/env bash
#SBATCH -J xb_quick
#SBATCH -o xb_quick.%j.out
#SBATCH -e xb_quick.%j.err
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 02:00:00
#SBATCH -A AST24021
#
# The cross network with the SHORT solver schedule (25 iterations instead of 450,
# same start, ends at rho 100 where the old one stops using the data), solved 8
# times with new noise inside one job and averaged. 8 x 97 = 776 network calls per
# tile against 1172 for ONE old run and 4688 for the old 4-run average.
# Clean frame and the four planted-star frames, both filters. RESUMABLE.
#
#   cd $WORK/mycode && sbatch overnight/solver/solver_quick.slurm
#
# Writes only new folders:
#   cmd_xq25_cross{,_ast1..4}          average of the 8 solves
#   cmd_xq25_cross{,_ast1..4}_a4, _b4  average of solves 1-4 and of 5-8
#   cmd_xq25_cross{,_ast1..4}_r0       one solve alone
# Second arm: 47 iterations, slow only through the noise levels where star positions are
# decided, 185 calls per solve (writes cmd_xw47_cross*):
#   sbatch --export=ALL,ARM=w47 overnight/solver/solver_quick.slurm
# Third arm: as q25, but each random map is used twice, once as +n and once as -n, on successive
# iterations (writes cmd_xq25p_cross*):
#   sbatch --export=ALL,ARM=q25p overnight/solver/solver_quick.slurm
# Safe arm: the old pace while star positions are decided, then a fast finish; 89 iterations,
# 353 calls per solve, 4 solves (writes cmd_xs89_cross*, with _a2 and _b2):
#   sbatch --export=ALL,ARM=s89 overnight/solver/solver_quick.slurm
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
module load cuda || true
export MYCODE_DIR=$PWD PY=${PY:-$WORK/ml-decon/.venv/bin/python} ML_DECON=${ML_DECON:-$WORK/ml-decon}
S=overnight/solver; ARM=${ARM:-q25}; REP=${REP:-$([ "$ARM" = s89 ] && echo 4 || echo 8)}; FRAMES=${FRAMES:-": :_ast1 :_ast2 :_ast3 :_ast4"}
export PRIOR=joint SCALE435=0.745 SCALE555=0.9224 CHUNK=32 CROSS=1 CROSS_ROLL=0 ITERS=${ITERS:-25} SEED=${SEED:-50}
case $ARM in
  q25)   export EXTRA="--rho-end 100 --repeats $REP" ;;
  w47)   ITERS=47; export EXTRA="--rho-knots 0:0.1,3:0.277,38:5.2,46:100 --repeats $REP" ;;
  q25p)  export EXTRA="--rho-end 100 --noise-mode pair --repeats $REP" ;;
  s89)   ITERS=89; export EXTRA="--rho-knots 0:0.1,80:4.956,88:100 --repeats $REP" ;;
  *) echo "unknown ARM=$ARM (q25 | q25p | s89 | w47)" >&2; exit 1 ;;
esac
export CK_JOINT=${CKDIR:-$ML_DECON/m32sim_arms}/ckpt_m32xb_cross/best.pt

# check everything before using GPU time
for f in run_cmd_quiet.sh admm_quiet.py; do [ -f "$S/$f" ] || { echo "missing $S/$f; copy overnight/solver to the cluster" >&2; exit 1; }; done
grep -q -- --repeats $S/admm_quiet.py || { echo "old $S/admm_quiet.py" >&2; exit 1; }
for f in red_pnp_deconvolve.py model_denoise.py train_conditional_diffusion.py cond_sample_npy.py psf_m32_v2_centred.fits psf_m32v_v2_centred.fits; do [ -f "$f" ] || { echo "missing $f in $PWD (submit from mycode)" >&2; exit 1; }; done
[ -f "$CK_JOINT" ] || { echo "missing checkpoint: $CK_JOINT" >&2; exit 1; }
for r in $FRAMES; do for b in f435w f555w; do [ -f "$ML_DECON/data/m32_fullj_sc${r#*:}_$b/val_observed.npy" ] || { echo "missing dataset m32_fullj_sc${r#*:}_$b" >&2; exit 1; }; done; done
PYTHONPATH=$PWD "$PY" $S/admm_quiet.py --help > /dev/null
"$PY" -c "import torch; c=torch.cuda.is_available(); print('torch', torch.__version__, 'cuda', c)
raise SystemExit(0 if c or '${ALLOW_CPU:-}' else 'no GPU visible')"

NET=$(sha256sum "$CK_JOINT" | cut -c1-12)      # another network must not continue this one's folder
for r in $FRAMES; do
  f=${r#*:}; export TAG=_sc$f OUT=cmd_x${ARM}_cross$f
  # a folder made with other settings must not be continued
  if [ -d "$OUT" ]; then [ "$(cat "$OUT/settings.txt" 2>/dev/null)" = "$EXTRA ITERS=$ITERS SEED=$SEED NET=$NET" ] || { echo "$OUT exists with other settings or another network; move it away or use another ARM name" >&2; exit 1; }; fi
  mkdir -p "$OUT"; echo "$EXTRA ITERS=$ITERS SEED=$SEED NET=$NET" > "$OUT/settings.txt"
  echo "##### $ARM ${f:-clean frame}   $(date +%T)"
  bash $S/run_cmd_quiet.sh data      # refuses if the dataset's input scale is wrong
  bash $S/run_cmd_quiet.sh solve
  "$PY" - "$OUT" "$REP" "${NTILES:-256}" <<'EOF'
import sys, numpy as np
from pathlib import Path
o, n = Path(sys.argv[1]), int(sys.argv[2]); h = n//2
for band in ("f435w", "f555w"):
    ch = sorted((o/band).glob("chunk_*"), key=lambda p: p.name); ch = [c for c in ch if c.is_dir()]
    r = [np.concatenate([np.load(c/f"val_recon_rep{i}.npy") for c in ch]).astype(float) for i in range(n)]
    assert len(r[0]) == int(sys.argv[3]) and np.allclose(np.mean(r, 0), np.load(o/band/"val_recon.npy"), rtol=1e-4, atol=1e-2)
    for tag, a in ((f"_a{h}", np.mean(r[:h], 0)), (f"_b{h}", np.mean(r[h:], 0)), ("_r0", r[0])):
        d = Path(f"{o}{tag}")/band; d.mkdir(parents=True, exist_ok=True); np.save(d/"val_recon.npy", a)
print("   wrote the two half averages and one single solve")
EOF
done
echo "ALL DONE $(date +%T)"
