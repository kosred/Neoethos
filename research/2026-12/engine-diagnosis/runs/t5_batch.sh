#!/bin/sh
# the same level experiment on two other pairs (cleaned data, their own spread)
cd /home/claude/work
while ! grep -q '^l_dist_clean' t4_batch.done; do sleep 20; done
D="NEO_DIAG_GA_FIX=1 NEO_DIAG_GA=1 NEO_DIAG_FIT=1 NEO_DIAG_ARCHIVE=2000"
L="START_MS=1325376000000 STAGE1=0.7369 TRAIN_END_MS=1569888000000 GENS=600"
rm -f t5_batch.done
run() { name=$1; shift; ./run_new.sh "$name" H4 D1 $D $L "$@"; echo "$name $(tail -1 tf/$name/run.log)" >> t5_batch.done; }
for pair in GBPUSD:0.75 AUDUSD:0.65; do
  s=${pair%:*}; sp=${pair#*:}
  R="CSV_DIR=/home/claude/work/csv_sym_clean/$s SPREAD_PIPS=$sp"
  run x_${s}_base1 $R
  run x_${s}_dist1 $R NEO_DIAG_LEVELS=dist
  run x_${s}_base2 $R
  run x_${s}_dist2 $R NEO_DIAG_LEVELS=dist
  run x_${s}_nullbase CSV_DIR=/home/claude/work/csv_sym_null/$s SPREAD_PIPS=$sp
  run x_${s}_nulldist CSV_DIR=/home/claude/work/csv_sym_null/$s SPREAD_PIPS=$sp NEO_DIAG_LEVELS=dist
done
