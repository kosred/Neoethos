#!/bin/sh
for spec in "oracle_luck MODE=oracle RHO=0.1" "noisy_luck MODE=noisy RHO=0.1" "real_luck MODE=real"; do
  set -- $spec; n=$1; shift
  /home/claude/work/run_real.sh $n "$@" GENS=1000 LEDGER=1 RUST_LOG=warn,neoethos_search::funnel=info,neoethos_search::trial_returns=info,neoethos_search::discovery=info
  echo "$n done"
done
echo alldone
