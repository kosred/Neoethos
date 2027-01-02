#!/bin/sh
for spec in "real_led MODE=real" "noisy_led MODE=noisy RHO=0.1"; do
  set -- $spec; n=$1; shift
  /home/claude/work/run_real.sh $n "$@" GENS=1000 LEDGER=1 RUST_LOG=warn,neoethos_search::funnel=info,neoethos_search::trial_returns=info,neoethos_search::discovery=info
  echo "$n done"
done
echo alldone
