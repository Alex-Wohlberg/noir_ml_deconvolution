#!/bin/bash
# A/B for the BRIGHT-END SCATTER, patches 0:32.
#
# THE MECHANISM. At the bright end the asinh Jacobian is ~14.47 mag per
# normalized unit, so the solver's residual iterate noise in z -- measured at
# std(dz) = 0.0056 on the 256-patch run -- becomes 0.081 mag of peak scatter and
# 0.053 mag of 3x3 box scatter. That is 2.1x the Olsen crowding floor, while the
# mid-range sources sit 3x BELOW it. Aperture, blending and the x0 clamp were
# all tested and refuted (diag_bright_scatter.py); the residual is a symmetric
# tail concentrated on the brightest sources, which is what iterate noise
# through an exponential Jacobian looks like.
#
# std(dz) ~ eps_err * sigma(t_min). Measured eps_err ~ 0.33, sigma(t=5) ~ 0.017.
# So there are two independent levers, and they cost different things:
#
#   A  --t-min 1     shrinks sigma(t_min) 2.5x. But a chain started at t=1 is a
#                    near-identity operator, so the prior stops contributing in
#                    the late iterations. Measured cost on 16 patches: purity
#                    86.8% -> 84.9%. NOT free.
#   B  --avg-last 20 averages the iterate noise instead of preventing it. The
#                    prior stays alive, so there should be no purity cost, and
#                    it is computationally free. Variance-only: this is why
#                    avg-last was correctly REFUTED as a fix for the bright-star
#                    HALO (a bias -- averaging cannot remove one) and is the
#                    right tool for this (a variance).
#
# BASELINE IS FREE: admm_m31bK50_C_wide_256 already covers patches 0:32 at these
# exact settings, so score its first 32 and do not re-run it.
#
# Everything except the named knob is C_tuned verbatim.
set -u
PY=/opt/conda/miniconda3/envs/py313/bin/python
CK=/home/alex/noir_ml/global/ml-decon/m31bK50_arms/ckpt_m31bK50_C_wide/best.pt
DATA=/home/alex/noir_ml/global/ml-decon/data/m31bK50
COMMON="--ckpt $CK --prior cond --data-dir $DATA --split val \
        --psf-file psf_50_true.fits --iters 1000 --denoise-steps 1 --rho 0.05 \
        --rho-scale 1.01 --lam 0.01 --eta 1.0 --t-max 80 --renoise --sparse-tau 0 \
        --n-show 0 --log-every 500 --seed 0"

run () {  # name, extra flags
    local out=$1; shift
    mkdir -p "$out"
    for lo in 0 16; do
        hi=$((lo + 16)); sub=$out/chunk_$(printf %03d "$lo")
        [ -f "$sub/val_recon.npy" ] && { echo "[skip] $sub"; continue; }
        echo "[run ] $out patches $lo:$hi  ($(date +%H:%M))"
        $PY -u admm_diffusion_deconvolve.py $COMMON --indices ${lo}:${hi} \
            "$@" --out-dir "$sub" > "$sub.log" 2>&1
        echo "       exit $?  ($(date +%H:%M))"
    done
    $PY - <<EOF
import glob, numpy as np
p = sorted(glob.glob("$out/chunk_*/val_recon.npy"))
np.save("$out/val_recon.npy", np.concatenate([np.load(x) for x in p], 0))
print("  $out ->", np.load("$out/val_recon.npy").shape)
EOF
}

run ab_tmin1     --t-min 1 --avg-last 2
run ab_avglast20 --t-min 5 --avg-last 20
echo "AB DONE"
