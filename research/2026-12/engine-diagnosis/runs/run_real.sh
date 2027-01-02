#!/bin/sh
# usage: run_real.sh NAME [env assignments...]
name=$1; shift
out=/home/claude/work/control/xp_$name
mkdir -p $out; cd $out || exit 1
rm -rf /tmp/neoethos_vortex_feature_runs /tmp/.tmp*
env MODE=real START_MS=1546300800000 END_MS=1735689600000 POP=200 GENS=20 OUT_DIR=$out \
  CONFIG_FILE=/home/claude/neoethos-exp/config.yaml RUST_LOG='warn,neoethos_search::funnel=info' "$@" \
  timeout 3000 /home/claude/neoethos-exp/target/release/examples/positive_control > run.log 2>&1
echo "exit=$?" >> run.log
