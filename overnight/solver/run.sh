#!/usr/bin/env bash
# start the one worker, memory capped, detached from the app
cd "$(dirname "$0")"; pgrep -f "python -u worker.py" >/dev/null && { echo already running; exit; }
OMP_NUM_THREADS=3 KMP_BLOCKTIME=0 OMP_WAIT_POLICY=PASSIVE setsid nohup ../capped.sh 3 /opt/conda/miniconda3/envs/py313/bin/python -u worker.py >> worker.log 2>&1 < /dev/null &
