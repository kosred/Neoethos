#!/bin/sh
cd /home/claude/work
while kill -0 5276 2>/dev/null; do sleep 10; done
rm -f exp_batch.done
./run_exp.sh h4_m30 H4 D1 STAGE1=0.5189 TRAIN_END_MS=1625097600000; echo m30 >> exp_batch.done
./run_exp.sh h4_m45 H4 D1 STAGE1=0.7814 TRAIN_END_MS=1664582400000; echo m45 >> exp_batch.done
./run_exp.sh h4_long H4 D1 START_MS=1325376000000 STAGE1=0.7369 TRAIN_END_MS=1569888000000; echo long >> exp_batch.done
