#!/bin/sh
cd /home/claude/work
while kill -0 5961 2>/dev/null; do sleep 5; done
echo null >> plant_batch.done
./run_exp.sh h4_long2 H4 D1 START_MS=1325376000000 STAGE1=0.7369 TRAIN_END_MS=1569888000000; echo long2 >> plant_batch.done
for rho in 0.2 0.1 0.05; do
  ./run_exp.sh h4_noisy$rho H4 D1 MODE=noisy RHO=$rho HORIZON=6; echo noisy$rho >> plant_batch.done
done
./run_exp.sh h4_oracle H4 D1 MODE=oracle HORIZON=6; echo oracle >> plant_batch.done
