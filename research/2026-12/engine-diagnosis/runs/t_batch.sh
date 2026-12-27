#!/bin/sh
# consistency-score search (elitist), one run after another
cd /home/claude/work
D="NEO_DIAG_GA_FIX=1 NEO_DIAG_GA=1 NEO_DIAG_FIT=1 NEO_DIAG_ARCHIVE=2000"
L="START_MS=1325376000000 STAGE1=0.7369 TRAIN_END_MS=1569888000000 GENS=600"
rm -f t_batch.done
./run_exp.sh h4_t_null15 H4 D1 $D CSV_DIR=/home/claude/work/csv_null; echo null15 >> t_batch.done
./run_exp.sh h4_t_p02_long H4 D1 $D MODE=noisy RHO=0.2 HORIZON=6 $L; echo p02_long >> t_batch.done
./run_exp.sh h4_t_real_long H4 D1 $D $L; echo real_long >> t_batch.done
./run_exp.sh h4_t_null_long H4 D1 $D CSV_DIR=/home/claude/work/csv_null $L; echo null_long >> t_batch.done
./run_exp.sh h4_t_real15 H4 D1 $D; echo real15 >> t_batch.done
