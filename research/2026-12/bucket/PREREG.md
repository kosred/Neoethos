# Bucket of strategies, brute force, fast indicators (frozen before the run)

The owner's idea, 28/12: no learning, try every indicator and combination, see which ones agreed with the market, keep a
bucket of 100 to 200 for each month, trade by confidence, and check that high confidence pays again and again.

**Data.** EURUSD, UTC. Indicators from the project's own release (M3, M5, M15, H1, last closed bar), prices from one-minute
bars. 2012 to 2024 only; every file ends before 2025-01-01.

**Moments.** Every full hour 07:00 to 19:00 London, Monday to Friday. Entry at the first price of that minute, exit at stop,
target or 21:00 London. If stop and target lie in one minute, the stop counts.

**Indicators.** All 1,929 columns of the engine per timeframe, unscaled, 7,716 in all. No slower timeframe. Averages, bands and
stops are read as last price minus the column. Six conditions each: top fifth and bottom fifth of the last 36 months, above
and below 0, rising, falling. A condition true in under 2% or over 60% of the window is dropped.

**Search, once per month.** Every condition, every pair, and the 500 best pairs of each list with every third condition, on the
36 months before that month. Score: the worst of the three years. At least 150 moments, 30 per year. Up to 100 strategies per
side that agree on at most half of their moments, one condition in at most 10.

**Three things to look for:** ±10 pips first (`dir10`), ±20 first (`dir20`), +20 before −10 for longs and the mirror for shorts
(`rr12`).

**Three ways to decide:** `all`, `top`, `proven` (see `evaluate.py`).

**Judged on** unseen months only: search 2015-01 to 2024-12, results from 2016-01, because the first year fills the records.
Costs 1.0 pip per round trip (measured spread 0.3 to 0.4 plus commission 0.65). Errors by week.

**Decision, 18 cells of direction and 126 of money:**

- *Information:* direction in the highest fifth of confidence above 50% with t of at least 3.5.
- *Candidate:* net pips per trade above 0 with t of at least 3.5 and at least 7 of 9 years up.
- A candidate goes unchanged to a second price source and to GBPUSD before anyone speaks of an edge. No candidate: the idea is
  closed for EURUSD by the hour, and the table is published as it is.
- One run. No change of limits, hours, costs or exits afterwards.

**Corrected before any result (Ariadne's review 6526893748):** which columns live at the price level is decided on 2012 to 2014
alone, the last known price no longer depends on whether a price follows, and a combination written in another order shares
one record. `check_later.py` replaces everything after a month with noise and finds the months up to it unchanged.

**Checks before the run.** The C search equals a slow one on invented data to the seventh digit. The engine's RSI at a moment
equals an RSI of our own from the last closed bar. With H1 columns only and one of them replaced by an invented indicator that
is right 60% of the time in 15% of the moments, 2016 to 2018: 54 to 56% in the highest fifth, 50% in the lowest. That trial
used real prices, so 36 months of H1 results mixed with the invented column were seen, and nothing was changed after them.
EURUSD 2016 to 2024 has been used by earlier tests of other ideas.

**Flaw found later by Ariadne (review 6530699770), not repaired here:** for `proven`, a strategy that is picked again while its record is open does
not renew it. When the first pick is 24 months old the record disappears, the second pick included. It touches only the `proven` votes.
