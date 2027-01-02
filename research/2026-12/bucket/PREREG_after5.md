# After +5 pips: does a wide hour before the entry mean that the trade runs on? (frozen before reading)

Ariadne's question (review 6528822648). One diagnostic on fills that exist (`latency.csv`, `standing`), no new fill, no new strategy.

| | Fixed |
|---|---|
| Range | high minus low of the last H1 bar closed at the decision, as the share of the 20 earlier weekdays at the same London hour that were narrower. Below 1/3 narrow, above 2/3 wide. Nothing later is read |
| Trades | every priced decision of `triples_dir10` at 10/10 that was once at least 5 pips ahead, all endings, timeouts included |
| Measure | pips from +5 to the end. A price without direction gives 0 in every group. The share that reaches +10 is shown, but it does not decide: a quiet market runs out of time more often, which looks like less continuation without being worth anything |
| Error | by week |

**Decision:** KEEP the range as an idea for a target only if wide minus narrow is above 0 with t of at least 2. Else DROP. Seen months, so KEEP
would prove nothing. **Expected:** DROP.

**Result, 28 December 2026: DROP**, one run of `e33721b1`, `after5.txt`. Wide minus narrow -1.02 pips (t -2.2): the difference
has the other sign. After a narrow hour the trades ran on by +0.87 pips (t 2.6, 618 trades), and `pairs_dir10` does not confirm it
(+0.32, t 0.9). Turning the rule round after seeing this would be a new idea on read months, so it is noted and not followed.
