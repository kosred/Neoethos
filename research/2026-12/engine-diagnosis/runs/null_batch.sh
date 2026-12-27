#!/bin/sh
cd /home/claude/work
while kill -0 6007 2>/dev/null; do sleep 10; done
rm -f null_batch.done
for s in 8 9; do
  ./run_exp.sh h4_null$s H4 D1 CSV_DIR=/home/claude/work/csv_null$s; echo null$s >> null_batch.done
done
./run_exp.sh h4_longnull H4 D1 CSV_DIR=/home/claude/work/csv_null START_MS=1325376000000 STAGE1=0.7369 TRAIN_END_MS=1569888000000; echo longnull >> null_batch.done
