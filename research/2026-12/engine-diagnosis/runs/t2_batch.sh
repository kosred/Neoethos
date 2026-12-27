#!/bin/sh
# replications and two restrictions: max 3 indicators, time exit after 6 bars
cd /home/claude/work
D="NEO_DIAG_GA_FIX=1 NEO_DIAG_GA=1 NEO_DIAG_FIT=1 NEO_DIAG_ARCHIVE=2000"
L="START_MS=1325376000000 STAGE1=0.7369 TRAIN_END_MS=1569888000000 GENS=600"
rm -f t2_batch.done
run() { name=$1; shift; ./run_exp.sh "$name" H4 D1 $D $L "$@"; echo "$name $(tail -1 tf/$name/run.log)" >> t2_batch.done; }
for v in "base:" "ind3:NEO_DIAG_MAXIND=3" "hold6:NEO_DIAG_MAXHOLD=6"; do
  tag=${v%%:*}; opt=${v#*:}
  run m_${tag}_real1 $opt
  run m_${tag}_null8 $opt CSV_DIR=/home/claude/work/csv_null8
  run m_${tag}_p02   $opt MODE=noisy RHO=0.2 HORIZON=6
done
for v in "base:" "ind3:NEO_DIAG_MAXIND=3" "hold6:NEO_DIAG_MAXHOLD=6"; do
  tag=${v%%:*}; opt=${v#*:}
  run m_${tag}_real2 $opt
  run m_${tag}_null9 $opt CSV_DIR=/home/claude/work/csv_null9
  run m_${tag}_p015  $opt MODE=noisy RHO=0.15 HORIZON=6
done
