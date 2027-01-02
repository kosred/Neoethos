#!/bin/sh
# cleaned data (no December 2014, usual tick volume): real and coin-flip
cd /home/claude/work
while ! grep -q '^m_hold6_p015' t2_batch.done; do sleep 20; done
D="NEO_DIAG_GA_FIX=1 NEO_DIAG_GA=1 NEO_DIAG_FIT=1 NEO_DIAG_ARCHIVE=2000"
L="START_MS=1325376000000 STAGE1=0.7369 TRAIN_END_MS=1569888000000 GENS=600"
rm -f t3_batch.done
run() { name=$1; shift; ./run_exp.sh "$name" H4 D1 $D $L "$@"; echo "$name $(tail -1 tf/$name/run.log)" >> t3_batch.done; }
run c_base_real1 CSV_DIR=/home/claude/work/csv_clean
run c_base_null7 CSV_DIR=/home/claude/work/csv_clean_null7
run c_base_real2 CSV_DIR=/home/claude/work/csv_clean
run c_base_null8 CSV_DIR=/home/claude/work/csv_clean_null8
run c_base_p02   CSV_DIR=/home/claude/work/csv_clean MODE=noisy RHO=0.2 HORIZON=6
