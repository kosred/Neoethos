# Only the surest 5% of the moments, on GBPUSD and USDJPY (frozen before either was searched)

**Where the rule comes from, on read months of EURUSD** (`sure.py`, `sure.txt`, votes `all`, first of +10 or -10 pips, 2016 to 2024):

| | all | top 20% | top 10% | top 5% | top 2% | top 1% |
|---|---|---|---|---|---|---|
| `triples_dir10` | 51.3 | 53.1 | 54.1 | **54.8** (1,444, t 3.5) | 55.5 | 58.3 (319) |
| `pairs_dir10` | 50.9 | 52.5 | 53.9 | 55.8 (1,488, t 4.4) | 56.0 | 56.0 (350) |

The surer the vote, the more often it is right, and the top 5% was above 50% in each of the nine years. For +-20 pips and for the other
two ways to vote there is no such order. At real quotes 2020 to 2024 the top 5% makes +0.09 pip after 0.65 of commission (t 0.2, 765 trades),
about zero. The cut at 5% was chosen after seeing this row, so only prices that this search never touched can judge it. GBPUSD
and USDJPY were used in other tests of this folder with other rules.

| | Fixed |
|---|---|
| Pairs | GBPUSD from 2012, USDJPY from July 2015, one-minute prices as in `../from-scratch/cache.py`, all before 2025 |
| Search | unchanged: every indicator at M3, M5, M15 and H1, all pairs of conditions and the best with a third, 36 months back, a new bucket each month |
| Unit | adaptive: a fifth of the average range 07:00 to 21:00 London of the 14 sessions before (about 20 pips on GBPUSD, 10 to 22 on USDJPY). It takes the place of 10 pips in the search and for every stop and target |
| Searched, judged | GBPUSD 2015 to 2024, judged from 2016. USDJPY from July 2018, judged from July 2019 |
| Moments | votes `all` in the top 5% of the six months before |
| Costs | minute prices: usual spread 0.5 and 0.4 pip and 6.5 dollars a lot. Then real bid and ask, 2020-04 to 2024-12, entry 0.1 s after the close of the bar |

**Decisions, one run each:**

1. *Does it repeat?* `triples_dir10`, both pairs together: direction above 50% with t by week of at least 2.5 REPEATS, else not.
2. *Does it pay?* the same at real quotes, one position at a time in each pair, stop and target 2 units, in units of the risk after all
   costs: PAYS above 0 with t of at least 2, NOT PROVEN above 0 with less, else DOES NOT PAY. 1:1 and 1:2 are shown.

`pairs_dir10`, the other shares, each pair and each year are shown and decide nothing. The count of months below 3% stands beside it.

**Expected, written before:** the direction repeats in part, near 53%, because the best row of a table shrinks. The costs are 5 to 6% of a
unit on GBPUSD and 6 to 11% on USDJPY, so 53% at one unit would be about zero and 55% would pay. About 1,300 trades at real
quotes cannot prove a gain of a few hundredths of the risk, so NOT PROVEN is the likely good outcome. If 1 fails, the rise on
EURUSD was the best of many rows and this road is closed.

**Added on 28 December before any vote of the two pairs was read** (Ariadne's review 6529809524): at real quotes every moment is also
filled on the opposite side. Half the difference is what the choice of the side is worth against a fair coin, with the costs
cancelled. It is shown and decides nothing. On the read months of EURUSD the surest 5% is worth +0.109 of the risk at 1:1 (t 3.2,
839 moments), 1.1 pips against 0.96 of costs.

**Result, 28 December 2026**, one run each at `99c31d15`, `pairs_judge.txt`, `pairs_report.txt`, every fill in `pairs_fills.csv`.

1. **DOES NOT REPEAT.** `triples_dir10`, top 5%: 51.0% of 2,284 (t 0.7). GBPUSD 51.5% (t 0.8), USDJPY 50.1% (t 0.0). The order by
   confidence is not there either: 50.4, 50.6, 50.9, 51.0, 52.5 from all to the top 2%, none with t above 1.3.
2. **DOES NOT PAY.** 2:2 at real quotes: 732 trades, 50.1% won, -0.002 of the risk after all costs (t -0.1). 1:1 -0.085 (t -2.8), 1:2 -0.045
   (t -1.0). The choice of side is worth +0.016 of the risk at 1:1 (t 0.5), on EURUSD it was +0.109.

So the rise from 51.3 to 54.8% on EURUSD was the best of many rows, and **this road is closed**, as written above before the run.
`pairs_dir10` at the top 20% shows 51.6% (t 2.6, 8,509 moments). It decided nothing before and decides nothing now: worth 0.3 pip on a
unit of 18.
