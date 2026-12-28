# Direction from the big charts, trigger from M15, with every indicator of the engine (frozen before the search)

The owner's idea in full: analysis on D1, H4 and H1, the trade on the small chart, and not with the classic eleven indicators of
`../topdown` but with all of them. The search of `PREREG.md` had no D1 and H4 and let any two conditions meet.

| | Fixed |
|---|---|
| Pairs | AUDUSD from 2012, USDCAD from July 2015. No bucket search has read them. Other tests of this folder have, with other rules |
| Indicators | all 1,929 columns on each of D1, H4 (from 17:00 New York), H1 and M15, last closed bar |
| Strategy | one condition of D1, H4 or H1 **and** one of M15 (`--cross`). Triples take the best of these and any third condition |
| The rest | as in `PREREG_pairs.md`: 36 months back, a new bucket each month, unit a fifth of the usual day range, full hours 07:00 to 19:00 London, end 21:00 |
| Searched, judged | AUDUSD 2015 to 2024, judged from 2016. USDCAD from July 2018, judged from July 2019 |
| Costs | usual spread 0.4 and 0.5 pip and 6.5 dollars a lot, then real bid and ask from April 2020 |

**Decisions, one run each, votes `all`, top 20% of confidence** (not 5%, that cut failed on GBPUSD and USDJPY):

1. `triples_dir10`, both pairs together, direction above 50% with t by week of at least 2.5: REPEATS. Else not.
2. At real quotes, one position at a time, stop and target 2 units, after all costs, in units of the risk: PAYS above 0 with t of at least 2,
   NOT PROVEN above 0 with less, else DOES NOT PAY.

Everything else is shown and decides nothing. A direction right in 53% or more would be needed to pay here.

**Expected, written before:** 50 to 51.5% and no money. D1 and H4 change slowly, so a month of hours holds only about 20 different days, and the
search will find many slow conditions that fitted three years by luck. If it fails, all charts from M3 to D1 with all indicators
have been asked on five pairs, and no further search of indicators for the next hours of a forex pair is justified.

**Checked before:** with the border the C search returns exactly the pairs of the full search that cross it, without it the same as
before (four borders, invented data). Bars of H4 and D1 begin at 17:00 New York and count only when closed.
