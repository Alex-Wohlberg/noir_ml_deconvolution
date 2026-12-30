cd /home/alex/noir_ml/mycode/overnight/2026-12-29_night/confirm; export OMP_NUM_THREADS=1; P="/opt/conda/miniconda3/envs/py313/bin/python -B"
while kill -0 215948 2>/dev/null; do sleep 5; done
../../capped.sh 3 $P simmake.py 20261232 > simmake.log 2>&1; ../../capped.sh 3 $P simfit.py 20261231 20261232 > simfit.log 2>&1; echo B done
