#!/bin/sh
# usage: run_tf.sh NAME BASE HIGHER [env assignments...]
name=$1; base=$2; higher=$3; shift 3
out=/home/claude/work/tf/$name
mkdir -p "$out"; cd "$out" || exit 1
rm -rf /tmp/neoethos_vortex_feature_runs /tmp/.tmp*
date -u +%s > start
env MALLOC_MMAP_THRESHOLD_=131072 MALLOC_TRIM_THRESHOLD_=131072 MALLOC_ARENA_MAX=2 MODE=real BASE="$base" HIGHER="$higher" START_MS=1546300800000 END_MS=1735689600000 \
  POP=200 GENS=1000 MAX_HOURS=2 OUT_DIR="$out" CSV_DIR=/home/claude/work/csv \
  CONFIG_FILE=/home/claude/neoethos-exp/config.yaml LEDGER=1 \
  RUST_LOG='warn,neoethos_search::funnel=info,neoethos_search::trial_returns=info,neoethos_search::discovery=info,neoethos_search::prefilter=info' \
  "$@" timeout 9000 /home/claude/neoethos-exp/target/release/examples/positive_control > run.log 2>&1
echo "exit=$?" >> run.log
date -u +%s > end
