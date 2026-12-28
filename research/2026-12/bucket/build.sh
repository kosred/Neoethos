#!/bin/bash
# build.sh <engine repo with the release example built> <data dir made by pair.py> <first month searched> [charts, the small one last: a pair then joins it with one of the others] ; STATES=1 for one bucket per state of the market
# all indicators at all moments, then the search month by month. Takes up where it stopped.
set -e
here=$(cd "$(dirname "$0")" && pwd); repo=$1 data=$(cd "$2" && pwd) first=$3 charts=$4
cd "$data"
sed 's/normalize_features: true/normalize_features: false/' "$repo/config.yaml" > config_raw.yaml
[ -f scan.so ] || gcc -O3 -march=native -shared -fPIC -o scan.so "$here/scan.c" -lpthread
if [ ! -f now.npy ]; then
  python3 "$here/chunks.py" $charts; mkdir -p raw
  while read -r tf k from to; do
    [ -f raw/${tf}_$k/names.txt ] && continue
    # an indicator that divides by zero somewhere in the warm-up stops the engine: then start 1,000 bars later, 9,000 to 7,000 remain
    for later in 0 1000 2000 3000; do
      rm -rf raw/${tf}_$k
      start=$(awk -F, -v from=$from -v later=$later 'NR > 1 && $1 >= from { if (n++ == later) { print $1; exit } }' csv/$tf.csv)
      (cd "$repo" && RUST_LOG=error CONFIG_FILE=$data/config_raw.yaml CSV_DIR=$data/csv BASE=$tf HIGHER= MODE=oracle START_MS=$start END_MS=$to \
        EXPORT_AT=$data/at/${tf}_$k.txt OUT_DIR=$data/raw/${tf}_$k target/release/examples/positive_control < /dev/null 2>&1 | tail -1)
      [ -f raw/${tf}_$k/names.txt ] && break
    done
  done < chunks.txt
  python3 "$here/features.py" . "$first" ${STATES:+--here} && python3 "$here/lines.py" build . && rm -r raw
fi
python3 "$here/bucket.py" "$data" months "$first" 2024-12 ${charts:+--cross} ${STATES:+--states}
