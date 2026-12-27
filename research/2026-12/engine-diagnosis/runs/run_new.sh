#!/bin/sh
# usage: run_exp.sh NAME BASE HIGHER [env assignments...]  (no /tmp cleanup; live entry, 1.0 pip)
name=$1; base=$2; higher=$3; shift 3
out=/home/claude/work/tf/$name
mkdir -p "$out"; cd "$out" || exit 1
date -u +%s > start
env MALLOC_MMAP_THRESHOLD_=131072 MALLOC_TRIM_THRESHOLD_=131072 MALLOC_ARENA_MAX=2 MODE=real BASE="$base" HIGHER="$higher" START_MS=1546300800000 END_MS=1735689600000 \
  POP=200 GENS=1000 MAX_HOURS=2 OUT_DIR="$out" CSV_DIR=/home/claude/work/csv \
  CONFIG_FILE=/home/claude/neoethos-exp/config.yaml LEDGER=1 NEO_DIAG_PIPS=1 NEO_DIAG_ENTRY_AT_SIGNAL_CLOSE=1 \
  SPREAD_PIPS=0.35 SLIPPAGE_PIPS=0 COMMISSION_PER_FILL=3.0 \
  RUST_LOG='warn,neoethos_search::funnel=info' \
  "$@" timeout 9000 /home/claude/work/pc_levels > run.log 2>&1
echo "exit=$?" >> run.log
date -u +%s > end
