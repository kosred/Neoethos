#!/bin/bash
# strength.sh <repo> <invented csv dir> <out dir>, jobs on stdin: name share_of_history correlation seed screen(0/1)
# How strong must a signal be before the search uses it? Invented market, no real price. The seed sets the noise and the GA.
repo=$1 csv=$2 out=$3; mkdir -p "$out"; cd "$repo" || exit 1
sed 's/^models:$/models:\n  search_runtime:\n    signal_screen: true/' config.yaml > "$out/screen.yaml"
while read -r name share rho seed screen; do
  [ -f "$out/$name.done" ] && continue
  config=config.yaml; [ "$screen" = 1 ] && config=$out/screen.yaml
  rm -rf "${out:?}/$name"
  STAGE1=$share CONFIG_FILE=$config RUST_LOG=error,neoethos_search::funnel=info CSV_DIR=$csv OVER_ERROR=1 GA_SEED=$seed NOISE_SEED=$seed \
    POP=200 GENS=200 MODE=noisy RHO=$rho OUT_DIR=$out/$name target/release/examples/positive_control < /dev/null > "$out/$name.log" 2>&1 && touch "$out/$name.done"
done
