cd /home/alex/noir_ml/mycode/overnight/2026-12-29_night/confirm; export OMP_NUM_THREADS=1; P="/opt/conda/miniconda3/envs/py313/bin/python -B"
while kill -0 215969 2>/dev/null || pgrep -f confirm/queueB.sh >/dev/null; do sleep 5; done
../../capped.sh 4 $P fit.py > fit.log 2>&1; tail -3 fit.log; echo A done
