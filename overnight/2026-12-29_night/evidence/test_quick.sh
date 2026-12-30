cd "$(dirname "$0")"; OMP_NUM_THREADS=1 nice -n 10 /opt/conda/miniconda3/envs/py313/bin/python -B test_evidence.py > work/tests.txt 2>&1
