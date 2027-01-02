# Top-down, as traders are taught to do it (frozen before any price was read for it)

The owner's objection: technical analysis means that as many indicators as possible point the same way, the direction comes from the
high charts and the entry from a small one, below 30 minutes. The search of `../bucket` decides on the full hour and never looks for
an entry on the small chart, and all its indicators come from the engine. So nothing here comes from the engine: `indicators.py`
is written from the textbook definitions.

**Direction.** Eleven indicators on the last closed D1 (New York day), H4 and H1 bar, 33 votes: price against EMA 20, 50 and 200, EMA
20 against 50, MACD (12, 26, 9) against its signal, RSI 14 and stochastic (14, 3) against 50, DI+ against DI-, the Ichimoku cloud,
Supertrend (10, 3), the last broken swing. Agreement is up minus down, divided by 33.

**1. Is the theory right?** (`theory`) At every full hour 07:00 to 17:00 London the majority names a side. What comes first by 21:00, one
unit its way or one against it? A unit is a fifth of the average range of the 14 days before. By size of the agreement: under
20%, 20, 40, 60, 80 and 90% and more. Seven pairs (EURUSD, GBPUSD, AUDUSD, NZDUSD, USDJPY, USDCHF, USDCAD), from 2012 or mid 2015 to
2024. RIGHT if the agreement from 80% on is above 50% with t by week of at least 2.5 and above the class under 20%. If it is
below 50% as clearly, many indicators in line say that the move is late. Otherwise they say nothing about the next hours.

**2. Does it earn?** (`trades`)

| | Fixed |
|---|---|
| Direction | D1 and H4 point the same way, agreement of all 33 at least 50, 70 or 90% |
| Entry | M5 or M15, 07:00 to 17:00 London. In the last 12 bars RSI 14 was below 40 (a pullback), now the close breaks the high of the 3 bars before. Mirrored for sales. Next minute's open |
| Stop | 1 pip behind the low of the last 12 bars, at least 0.3 and at most 2 units away |
| Target | 2, 3 or 5 times the risk |
| End | 21:00 London of the same day, or of the fifth trading day |
| Costs | usual spread 0.3 to 0.6 pip, 6.5 dollars a lot, 0.5 pip a night. Stop and target in one minute count as the stop, a gap fills at the open |
| Positions | one per pair |

36 rules. The one with the best t on 2012 to 2018, all pairs together, is judged on 2019 to 2024: PASS above 0 after costs with t by
week of at least 2. All 36 are shown for both periods. These years were read by other tests of this folder, not with these rules.

**Expected, written before:** 1 near 50% at every size, perhaps a little below. 2 FAIL. A random walk with these costs loses about
5 to 15% of the risk per trade, more with the close stops of M5.

**Result, 28 December 2026**, one run each of `19cbf74a`, `theory.txt`, `trades.txt`.

1. **The agreement of classic indicators says nothing.** From 80% on the majority is right in 50.1% of 44,910 moments (t 0.3), under 20% in 50.0%.
   With all 33 in one line 49.2% (7,670, t -0.9). It does not say the opposite either.
2. **FAIL.** The rule chosen on 2012 to 2018 loses 0.22 of the risk per trade on 2019 to 2024 (184 trades, t -2.2). All 36 lose in both
   periods, before costs as well. For M5, 1:2, out by the evening, both periods together: -0.026, -0.040 and -0.075 of the risk before costs at an
   agreement of 50, 70 and 90% (t -2.2, -2.6, -2.9). The more indicators agree, the worse the entry with them. That fits the
   owner's thought that the crowd is trapped, but it was seen after the fact, and the costs of 0.11 are larger than what the opposite
   side would earn.
