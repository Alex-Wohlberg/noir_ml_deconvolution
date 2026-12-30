#!/bin/bash
# Score the three new m32-sim arms against the standing m32 prior.
#
# WHAT IS HELD CONSTANT. Everything except the checkpoint. Same data dir, same
# val patches, same PSF, same solver knobs, same norm handling. The checkpoint
# is the only variable, which is the only way the m31bK50 arm comparison was
# readable.
#
# WHY 400 ITERS AND NOT THE 1000 THE OLD m32sim RUNS USED. Cost: the 4.23M
# prior is 3.16 s per forward call at 128 px on 8 CPU cores (no GPU on this
# host), so 1000 iters x 4 patches is 3.5 h PER WIDE ARM. --rho-end pins the
# rho schedule's ENDPOINT instead of its per-step ratio, so 400 iters traverse
# the identical sigma range as the reference 1000 x 1.006^k, just in coarser
# steps: 0.1 * 1.006^999 = 39.4. Cost is then the only thing that changed,
# which is the same discipline that made the Phase-10 chain-length result
# readable. Absolute numbers may be slightly conservative vs 1000 iters; the
# BETWEEN-ARM comparison is unaffected because every arm gets the same budget.
#
# WHY --sparse-tau 0, when 2.0 is defensible on a 94.5%-zero truth. Because
# the prox would clip every arm's background to the same place and make the
# floor column uninformative -- and the background is exactly where the
# sky-aug arm (W) is supposed to differ from the no-aug arm (N). Tau 0 also
# keeps per-source faint-end photometry unbiased, which tau 2.0 does not
# (+0.42 mag in the faintest bin). Rerun at 2.0 only if purity is the question.
#
# WHY --t-min 1, not the 10 the old m32sim runs used: worth +5.6 pp
# completeness on m31bK50 with nothing else changed.
#
# WHY --gain 0.824 --sky 275, WHICH THE OLD m32sim RUNS DID NOT USE. They ran
# the solver defaults, gain 1.0 / sky 0.0. Measured on these exact 4 patches,
# the TRUTH's own data residual ||A x_truth - b||/||b|| is:
#
#     gain 1.0   sky 0       0.4230   <- the old m32sim runs, and my first pass
#     gain 1.0   sky auto    0.3015
#     gain 0.917 sky auto    0.2534   (gain from gen_data's block-mean fit)
#     gain 0.824 sky 275     0.1423   <- joint least-squares fit, per patch
#                                        0.824/277, 0.824/275, 0.828/275, 0.832/274
#
# i.e. under the defaults the operator cannot explain 42% of the measurement
# before any solver runs. A first pass at gain 1/sky 0 sat at ||Az-b|| = 0.53
# to 0.59 -- WORSE than the truth itself -- because the truth is a catalogue
# rendering with 94.50% exact zeros and no diffuse component, so a ~275-count
# pedestal has nowhere to live and the solver must manufacture it out of
# sources. That is a far larger effect than any difference between these four
# priors, which is the thing being measured. Same argument, same conclusion as
# admm_f555_skyaug.sh (which fit 0.809/282.67 on the 64-px patches).
#
# The fit uses the truth, so it is an oracle calibration -- but it is a single
# forward-model constant shared identically by all four arms, not a per-arm
# knob, so it cannot flatter any one of them. MATCH 0.1423, do not beat it: a
# solver landing far below the truth's row is fitting model error.
# --sky auto is rejected: it takes each patch's own observed MEDIAN (386, 383,
# 378, 367) which includes source flux and so overshoots the true 275 pedestal.
#
# WHY --split-norms: the baseline checkpoint was trained on the 64-px dataset
# and carries ITS norm (obs median 385.2510) while the data dir here is the
# 128-px one (385.6641). split-norms decodes the stored patches with the data
# dir's norm while the network keeps its own -- correct for the baseline, and
# an exact no-op for the three new arms, whose checkpoint norm already equals
# the data dir's. Uniform flag, no arm handled specially.
set -euo pipefail

PY=${PY:-/opt/conda/miniconda3/envs/py313/bin/python}
ARMS=/home/alex/noir_ml/global/ml-decon/m32sim_arms
DATA=/home/alex/noir_ml/global/ml-decon/data/m32_sim_f555w_p128

export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8

COMMON="--prior cond --data-dir $DATA --split val --indices 0:4 \
        --psf-file psf_m32sim_f555w.fits \
        --iters 400 --denoise-steps 1 --rho 0.1 --rho-end 39.4 --lam 0.005 \
        --eta 1.0 --t-max 90 --t-min 1 --renoise --avg-last 2 \
        --gain 0.824 --sky 275.0 \
        --sparse-tau 0 --split-norms --seed 0"

# SUFFIX/EXTRA exist so the significance-cut pass is the SAME script with one
# flag added, rather than a fork that can drift from the settings block above.
#   SUFFIX=_dchi4 EXTRA="--min-dchi2 4" ./run_m32sim_arms.sh
# --min-dchi2 is an IN-LOOP cut (it switches on at --min-dchi2-start * iters,
# default 0.75, so iter 300 of 400), which is why it needs a re-solve and
# cannot be applied to a finished val_recon.npy.
SUFFIX=${SUFFIX:-}
EXTRA=${EXTRA:-}

run () {  # run <out-dir> <ckpt>
    echo "=== $1$SUFFIX  ($(date +%H:%M:%S))"
    $PY -u admm_diffusion_deconvolve.py --ckpt "$2" $COMMON $EXTRA \
        --out-dir "$1$SUFFIX" 2>&1 | tee "$1$SUFFIX.log"
}

# Cheap arms first, so there is a readable signal before the wide ones land.
BASE () { run admm_m32sim_base  /home/alex/noir_ml/global/ml-decon/checkpoints_m32_normless/best.pt; }
S    () { run admm_m32sim_S     $ARMS/ckpt_m32sim_f555w_small/best.pt; }
N    () { run admm_m32sim_N     $ARMS/ckpt_m32sim_f555w_wide_noaug/best.pt; }
W    () { run admm_m32sim_W     $ARMS/ckpt_m32sim_f555w_wide/best.pt; }

[ $# -gt 0 ] || set -- BASE S N W
for arm in "$@"; do
    case "$arm" in
        BASE|S|N|W) "$arm" ;;
        *) echo "unknown arm '$arm' (want BASE S N W)" >&2; exit 2 ;;
    esac
done
echo "all done $(date +%H:%M:%S)"
