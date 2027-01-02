#!/bin/sh
cd /home/claude/work
while kill -0 999999 2>/dev/null; do sleep 5; done
rm -f fit_batch.done
./run_exp.sh h4_fix1_planted H4 D1 MODE=noisy RHO=0.2 HORIZON=6 RISK_FIXED=0.01 NEO_DIAG_HANDMADE=1; echo fix1_planted >> fit_batch.done
./run_exp.sh h4_fix1_real H4 D1 RISK_FIXED=0.01; echo fix1_real >> fit_batch.done
./run_exp.sh h4_fix1_null H4 D1 RISK_FIXED=0.01 CSV_DIR=/home/claude/work/csv_null; echo fix1_null >> fit_batch.done
./run_exp.sh h4_prop_planted H4 D1 MODE=noisy RHO=0.2 HORIZON=6 DISCOVERY_MODE=prop_firm; echo prop_planted >> fit_batch.done
