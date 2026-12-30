#!/bin/bash
# The W (wide + sky-aug) prior on the MEASURED m32 ef frame, at two solver
# settings, compared against l160.
#
# l160 IS NOT A TRUTH. It is another group's deconvolution of the same real
# data. Every agreement column is symmetric -- "closer to l160" is not "more
# correct". The one objective column is fwd_resid: how well each image
# reproduces the MEASURED ef frame through the forward operator. It must be
# computed on the MOSAIC, never per patch (a 31-px PSF on a 64-px patch wraps
# so hard that l160 itself scores 0.61 against the 0.168 it really achieves),
# which is why all 64 patches are run: the region is 512^2 at patch 64 stride
# 64, exactly an 8x8 tiling, and compare_ef_all needs the whole thing.
#
# WHY W AND NOT N. N wins the m32-sim catalogue by 18 real sources, but this is
# the transfer target, and three things favour W here:
#   1. sky-aug exists FOR THIS FRAME. It was measured as a no-op on the sim
#      (per-patch pedestal spread 1.34x) and kept purely as insurance for the
#      real ef/Klong frames, whose pedestal varies 250x and where the r=+0.93
#      sky leak was actually measured.
#   2. W has the best purity of the four arms (72.4% under the significance
#      cut vs N's 68.9%) and the lowest background floor (bkg0 0.038 vs 0.058).
#      On measured data with no truth, a fabricated source cannot be caught.
#   3. W has the highest concentration (0.709 vs N's 0.667) and the lowest
#      interior RMSE (901 vs 973).
#
# DOMAIN CAVEAT, AND IT IS LARGE. W is trained on SIMULATED f555w patches at
# 128 px; this is REAL data in a different band, run at 64 px. The dataset
# bridges the flux domain by matching background statistics (meta.json:
# scale_a 1.4503, ef clipped median 191.15 -> the f555 domain's 385.25), and
# compare_ef_all refits a gain AND offset per panel before scoring, so the
# comparison is of STRUCTURE. Absolute calibration should not be trusted.
# Running a 128-px-trained net at 64 px is legitimate ONLY because --norm none
# makes it size-agnostic; it does mean the 85-px receptive field saturates.
#
# SKY: 247.0, NOT the 106.573 the first pass used. THAT WAS A BUG, and it is
# the same one caught on the m32 sim.
#
# meta.json's `sky_const_for_l160_like_x` = 106.573 is, as its name says, the
# sky for an x that is L160-LIKE -- a full image that already CONTAINS M32's
# diffuse light. The dataset was built with --matched-reference, so the stored
# ideal is a*G*l160 + 106.573 and psf*ideal reproduces ef with NO extra sky
# (measured: 0.1395, versus 0.2634 if 106.573 is added again).
#
# But OUR prior emits a sparse point-source field, trained on m32-sim truths
# that are 94.5% exact zeros with no diffuse component. For such an x the
# diffuse light has nowhere to live, so it must go in the operator. Measured
# forward residual of the first pass's own reconstruction against sky:
#
#     106.57 (what ran) 0.3962 | 200 0.2573 | 230 0.2335
#     247.02            0.2274 | 262 0.2269 | 270.65 0.2287 | 300 0.2458
#     382.98 (--sky auto)      0.3569   <- overshoots: the observed median
#                                          includes source flux
#
# 247.02 is the sigma-clipped background of the REFERENCE, so it is an estimate
# of the diffuse light derived from l160 rather than from our own output -- not
# circular -- and it sits within 0.3% of the achievable optimum. At 106.573 the
# solver was manufacturing ~150 counts/px of diffuse light out of point
# sources, which is exactly the failure the m32-sim gain/sky work diagnosed.
#
# CONSEQUENCE FOR SCORING: x is now the field with BOTH the pedestal and the
# diffuse background removed, so the correct reference is `ideal - 247.02`,
# not the stored ideal. Scoring against the stored ideal understates flux
# (0.391 reported vs 0.525 against ideal-106.573) and is what put a +376
# constant into the display panels.
#
# --sparse-tau 0 IS LOAD-BEARING: the script DEFAULTS TO 2.0 and would
# otherwise silently apply a hard threshold to both arms.
set -euo pipefail
cd "$(dirname "$0")"

# PORTABLE PATHS. Everything below is overridable, because this runs both on
# the 8-core CPU box (~14 h for a 1000-iter arm) and on Vista.
#
#   Vista:  export ML=/work/11702/alexwohlberg/vista/ml-decon
#           export PY=python                      # or the module's python
#           export OMP_NUM_THREADS=<cores>        # and drop it if using a GPU
#
# ML is the ml-decon checkout; MYCODE is this directory. Both default to the
# laptop layout so nothing changes for local runs.
ML=${ML:-/home/alex/noir_ml/global/ml-decon}
MYCODE=${MYCODE:-$(cd "$(dirname "$0")" && pwd)}
PY=${PY:-/opt/conda/miniconda3/envs/py313/bin/python}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}

DATA=${DATA:-$ML/data/m32_ef_v2_f555w}
CKPT=${CKPT:-$ML/m32sim_arms/ckpt_m32sim_f555w_wide/best.pt}
PSF=${PSF:-$MYCODE/psf_m32_v2_centred.fits}

for p in "$DATA/val_observed.npy" "$DATA/norm.json" "$DATA/meta.json" "$CKPT" "$PSF"; do
    [ -e "$p" ] || { echo "MISSING: $p" >&2; exit 3; }
done
echo "[paths] ML=$ML"; echo "[paths] DATA=$DATA"; echo "[paths] CKPT=$CKPT"

COMMON="--ckpt $CKPT --prior cond --data-dir $DATA --split val --indices 0:64 \
        --psf-file $PSF --split-norms --gain 1.0 --sky 247.02 \
        --denoise-steps 1 --eta 1.0 --sparse-tau 0 --clamp 0.0 1.0 \
        --seed 0 --weights ema --n-show 0"

# ALEX's settings, as specified: ds 1, iters 1000, rho-scale 1.006, t 80->10,
# rho 0.1, eta 1. lam was not specified, so 0.01 -- the value used in the
# m31bK50 run these settings came from.
USER_SET="--iters 1000 --rho 0.1 --rho-scale 1.006 --lam 0.01 \
          --t-max 80 --t-min 10"

# Alex's settings with the ONE change he asked for: t-min 1 instead of 10.
# Why it is not cosmetic -- the t-min 10 version's own schedule printout:
#     k=0:t=80  k=250:t=80  k=500:t=37  k=750:t=14  k=999:t=10
#     clamped at t_max for 277 iters, at t_min for 186
# so 46% of the 1000 iterations run at a PINNED timestep and the last 186 do no
# annealing at all. t-min 1 lets that tail keep descending. Independently worth
# +5.6 pp completeness on m31bK50 with nothing else changed.
USER_SET_T1="--iters 1000 --rho 0.1 --rho-scale 1.006 --lam 0.01 \
             --t-max 80 --t-min 1"

# MY settings: the m32-sim config. Fewer iterations but --rho-end pins the
# schedule ENDPOINT so the sigma range traversed is the same as a 1000-iter
# 1.006^k run (0.1 * 1.006^999 = 39.4); plus t-min 1 (worth +5.6 pp on
# m31bK50), --renoise, and --avg-last 2 (the residuals never converge by
# construction, so averaging the last iterates is free).
MY_SET="--iters 400 --rho 0.1 --rho-end 39.4 --lam 0.005 \
        --t-max 90 --t-min 1 --renoise --avg-last 2"

run () { echo "=== $1  ($(date +%H:%M:%S))"; \
         $PY -u admm_diffusion_deconvolve.py $COMMON ${@:2} \
             --out-dir "$1" 2>&1 | tee "$1.log"; }

# Mine first: it is 2.5x cheaper, so there is a readable result sooner.
MINE  () { run ef_W_mysettings     $MY_SET; }
ALEX  () { run ef_W_alexsettings   $USER_SET; }
ALEX1 () { run ef_W_alex_tmin1     $USER_SET_T1; }

[ $# -gt 0 ] || set -- MINE ALEX
for a in "$@"; do
    case "$a" in MINE|ALEX|ALEX1) "$a" ;;
                 *) echo "unknown arm '$a'" >&2; exit 2 ;; esac
done
echo "all done $(date +%H:%M:%S)"

cat <<'EOF'

SCORE IT WITH BOTH STRETCHES:
  for s in asinh linear; do
    python compare_ef_all.py \
      --arm "W mine=ef_W_mysettings:m32_ef_v2_f555w" \
      --arm "W alex=ef_W_alexsettings:m32_ef_v2_f555w" \
      --stretch $s --out ef_out/W_two_settings_$s
  done
Read fwd_resid first (objective); every other column is agreement with a rival.
EOF
