#!/bin/sh
# price levels as distance from the close (dist) or removed (drop)
cd /home/claude/work
D="NEO_DIAG_GA_FIX=1 NEO_DIAG_GA=1 NEO_DIAG_FIT=1 NEO_DIAG_ARCHIVE=2000"
L="START_MS=1325376000000 STAGE1=0.7369 TRAIN_END_MS=1569888000000 GENS=600"
rm -f t4_batch.done
run() { name=$1; shift; ./run_new.sh "$name" H4 D1 $D $L "$@"; echo "$name $(tail -1 tf/$name/run.log)" >> t4_batch.done; }
run l_dist_real1 NEO_DIAG_LEVELS=dist
run l_dist_null8 NEO_DIAG_LEVELS=dist CSV_DIR=/home/claude/work/csv_null8
run l_dist_p02   NEO_DIAG_LEVELS=dist MODE=noisy RHO=0.2 HORIZON=6
run l_dist_real2 NEO_DIAG_LEVELS=dist
run l_dist_null7 NEO_DIAG_LEVELS=dist CSV_DIR=/home/claude/work/csv_null
run l_drop_real1 NEO_DIAG_LEVELS=drop
run l_drop_null8 NEO_DIAG_LEVELS=drop CSV_DIR=/home/claude/work/csv_null8
run l_dist_clean NEO_DIAG_LEVELS=dist CSV_DIR=/home/claude/work/csv_clean
