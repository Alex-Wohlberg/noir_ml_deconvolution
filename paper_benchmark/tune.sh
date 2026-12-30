cd "$(dirname "$0")"; export NP=1; i=0
run () { [ -f cache/tn_n$1_s$2_$3_$4.npy ] || /opt/conda/miniconda3/envs/py313/bin/python psffit.py tune tn_n$1_s$2_$3_$4 $1 $2 $3 $4 0,9,18,27; }
if [ "$1" = a ]; then run 2.5 3.5 global new; run 4 3.5 global new; run 3 3.5 mmm new; run 3 3.5 median new; else run 3 3.5 global new; run 3 3.5 low new; run 3 3.5 global all; run 3 5 global new; fi; echo DONE $1
