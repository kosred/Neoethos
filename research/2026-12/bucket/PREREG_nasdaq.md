# The same bucket on the Nasdaq future (frozen before the run)

On EURUSD high confidence was right in 52.8 to 53.1% of the moments, worth 0.4 to 0.8 pip, against 1 pip of costs. The Nasdaq
future costs less for what it moves. Same search, same bucket, same ways to decide, nothing tuned.

**Data.** `NQ_1min_*.parquet`, 2015 to 2024 (`../band/files.sha256`), UTC, joined at the 40 contract switches with the steps
measured in `../band`. Later prices are divided, so nothing earlier changes. The engine sees logarithms of the price: 0.0001
is one basis point at any level. All 7,716 columns at M3, M5, M15 and H1.
Added before any result: a bar is left out when it and the two before it did not move at all, because in a trading halt two
indicators divide by a range of zero and the engine rightly refuses.

**Moments.** Every half hour 10:00 to 15:00 New York on regular sessions, exit at the close at the latest.

**Unit.** d is a fifth of the average range of the 14 sessions before (median 15 to 48 basis points a year). It takes the place
of 10 pips: first of +d or -d, first of +2d or -2d, +2d before -d, and the same seven exits.

**Costs.** 1.5 index points a round trip, in basis points of the entry (2.0 in 2019, 0.8 in 2024). That is 4 to 9% of d, where
EURUSD pays 10%.

**Search** 2018-01 to 2024-12 on the 36 months before each month, **judged** 2019-01 to 2024-12.

**Decision, one run:**

- *Does it repeat?* Only the two cells that passed on EURUSD: `triples_dir10` with `all` and `pairs_dir10` with `proven`, highest fifth
  of confidence. Direction above 50% with t of at least 2.5.
- *Does it pay?* The same two cells, mean net of 10/10, 10/20 and 20/20 above 0 with t of at least 2.5 and at least 4 of 6 years up.
- Every other cell counts only with t of at least 3.5, as before.
- **Known weakness, stated before:** six years give about 3,300 high-confidence moments. An effect as small as on EURUSD would be
  worth about half a basis point net and would most likely not reach t 2.5. A FAIL here does not separate "nothing" from
  "small". A PASS goes to a second price source before anyone speaks of an edge.

**Corrected before any result (Ariadne's review 6527654233):** the cost uses the opening price of the entry minute, as the fill
does (it moved by at most 2%). A target counts only when it was touched. Only files up to 2024 are opened. `switch.csv` and
`switch.py` show how the contract steps were measured: a step is known two traded hours after its switch. In two of the 40
switches (12 December 2016 and 14 December 2021, both during the session) a few moments of that afternoon use it earlier.

**Paused on 28 December, unread.** The search had reached 2018-07 when Ariadne relayed that the owner wants EURUSD only for now.
The seven finished months are kept, nothing was judged.
