#!/usr/bin/env bash
# Test Polyak averaging of the final K z-iterates (stage 8 sweep).
cd /home/alex/noir_ml/mycode
/opt/conda/miniconda3/envs/py313/bin/python -u admm_tune.py --stage 8 \
  --indices 0:6 --configs admm_tune_out/stage8.json > admm_tune_out/stage8.log 2>&1
echo STAGE8_DONE >> admm_tune_out/stage8.log
