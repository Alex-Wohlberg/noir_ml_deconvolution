# scores with one training paused, to stay within two processes
cd ~/noir_ml/mycode/overnight/sim; P=$(pgrep -f "python ab_net.py old 5000 2" | tail -1); [ -n "$P" ] && kill -STOP $P
../capped.sh 2 /opt/conda/miniconda3/envs/py313/bin/python ab_score.py $1 > ab_score_$2.txt 2>&1; [ -n "$P" ] && kill -CONT $P; echo finished >> ab_score_$2.txt
