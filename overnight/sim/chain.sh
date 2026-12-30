cd ~/noir_ml/mycode/overnight/sim; PY=/opt/conda/miniconda3/envs/py313/bin/python; export OMP_NUM_THREADS=1
while pgrep -f "ab_net.py (old|new) 2500 2" >/dev/null; do sleep 5; done
../capped.sh 1 $PY ab_net.py lvl 2500 2 > ab_lvl_s2.log 2>&1 &
../capped.sh 2 $PY ab_score.py 2 > ab_score_seed2_partial.txt 2>&1; wait
../capped.sh 2 $PY ab_score.py 2 > ab_score_seed2.txt 2>&1; ../capped.sh 2 $PY ab_score.py 1,2 > ab_score_both.txt 2>&1; echo CHAINDONE >> ab_score_both.txt
