#!/bin/bash
# Re-measure everything after the conditioning-channel transcode fix
# (admm_psf_cond.py now re-encodes *_observed.npy into the CHECKPOINT's asinh
# domain instead of feeding the directory's own fit through untouched).
#
# Arm 1: the PSF envelope -- all 24 bank PSFs, val patches of each dir.
#        train/ dirs = PSF SEEN during training, holdout/ = PSF UNSEEN.
#        Pairing each metric with that PSF's MTF@Nyquist/2 separates the
#        operator ceiling from any generalization gap.
# Arm 2/3: the two f555w datasets, PSF-cond vs the plain normless prior,
#        identical solver so the prior is the only variable.
set -u
PY=/opt/conda/miniconda3/envs/py313/bin/python
PSFCK=/home/alex/noir_ml/global/ml-decon/checkpoints_psf_cond/best.pt
NORMCK=/home/alex/noir_ml/global/ml-decon/checkpoints_m32_normless/best.pt
SIM=../global/ml-decon/data/m32_sim_f555w
EF=../global/ml-decon/data/m32_ef_v2_f555w

$PY -u admm_psf_cond.py --ckpt $PSFCK \
  --data-dir $(ls -d data/f555_jitter/train/var_* data/f555_jitter/holdout/var_*) \
  --out-dir admm_psf_envelope --n-patches 4 --iters 200 > admm_psf_envelope.log 2>&1
echo "envelope done"

for arg in "--ckpt $PSFCK:admm_psf_f555w_fix" "--cond-ckpt $NORMCK:admm_normless_f555w_fix"; do
  ck=${arg%%:*}; out=${arg##*:}
  $PY -u admm_psf_cond.py $ck --data-dir $SIM --psf psf_m32sim_f555w.fits \
    --out-dir $out --n-patches 16 --iters 200 > $out.log 2>&1
  echo "$out done"
done

for arg in "--ckpt $PSFCK:admm_psf_ef_fix" "--cond-ckpt $NORMCK:admm_normless_ef_fix"; do
  ck=${arg%%:*}; out=${arg##*:}
  $PY -u admm_psf_cond.py $ck --data-dir $EF --psf psf_m32sim_f555w.fits \
    --gain 0.83694 --sky 266.31 \
    --out-dir $out --n-patches 16 --iters 200 > $out.log 2>&1
  echo "$out done"
done
echo "ALL DONE"
