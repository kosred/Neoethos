#!/bin/sh
# Same setup as the 15-month baseline; only the data or one column changes.
cd /home/claude/work
while kill -0 5624 2>/dev/null; do sleep 10; done
rm -f plant_batch.done
./run_exp.sh h4_base H4 D1; echo base >> plant_batch.done
./run_exp.sh h4_m45 H4 D1 STAGE1=0.7814 TRAIN_END_MS=1664582400000; echo m45 >> plant_batch.done
./run_exp.sh h4_null H4 D1 CSV_DIR=/home/claude/work/csv_null; echo null >> plant_batch.done
for rho in 0.2 0.1 0.05; do
  ./run_exp.sh h4_noisy$rho H4 D1 MODE=noisy RHO=$rho HORIZON=6; echo noisy$rho >> plant_batch.done
done
./run_exp.sh h4_oracle H4 D1 MODE=oracle HORIZON=6; echo oracle >> plant_batch.done
