#!/bin/sh
# Discovery reruns: live-like entry and realistic costs, with per-trade pip diagnostics.
cd /home/claude/work
export NEO_DIAG_PIPS=1
for tf in "h4 H4 D1" "h1 H1 H4,D1"; do
  set -- $tf
  ./run_tf.sh ${1}_live_c10 $2 $3 NEO_DIAG_ENTRY_AT_SIGNAL_CLOSE=1 SPREAD_PIPS=0.35 SLIPPAGE_PIPS=0 COMMISSION_PER_FILL=3.0
  ./run_tf.sh ${1}_live_c04 $2 $3 NEO_DIAG_ENTRY_AT_SIGNAL_CLOSE=1 SPREAD_PIPS=0.4 SLIPPAGE_PIPS=0 COMMISSION_PER_FILL=0
  ./run_tf.sh ${1}_engine_c165 $2 $3
  echo "$1 done" >> batch_cost.done
done
