# Noise band rule on the Nasdaq future

Frozen at `baf86735` by Ariadne's review 6525058895 in PR #62, and run once on 28 December 2026. Result: **PASS**, see
`results.txt`. The text below is unchanged since the freeze.

**Correction after the run:** the authors' question Q13 names the Nasdaq future too, January 2007 to September 2024. Only 64 of
our sessions lie after it. What is said below about a sister market outside their sample is wrong in that respect.

## Question

Does the published rule of Zarattini, Aziz and Barbon ("Beat the Market", 2024, SPY) earn money after our costs on a
market that costs little for how much it moves? This is a replication on a sister market, not independent evidence:
their sample is May 2007 to April 2024. Only May to December 2024 lies after it.

## Data

`mdelcristo/NQ-F_1min_OHLCV_Parquet` on Hugging Face, one file a year, 2015 to 2024 (hashes in `files.sha256`). The card gives only a
licence (MIT). What the files are was established from the files, before any rule was run:

| Point | Finding |
|---|---|
| Clock | UTC, a stamp is the start of its minute. The volume jump sits at 09:30 New York in winter, in summer and in the March weeks when only the US has changed its clock |
| Rows | 3,471,161, no missing values, no impossible bar, every price on the 0.25 tick |
| Double stamps | 224. None has another price, 194 have another volume, by a factor of two. The first row is kept. 64 lie inside sessions |
| Sessions | The calendar is separate, `sessions.csv`: 2,516 days of the New York stock market with their closes, 20 at 13:00, from `pandas_market_calendars` 5.7.3. The bars show the same days and closes, except that 21 July 2020 is missing. The future also trades until 13:00 on stock market holidays: those days are out |
| Minutes | 54 are missing inside all sessions, none of them the 09:30 or the closing one |
| Contract | Front month, prices not adjusted. All 40 changes happen between sessions, `left_out.csv`. The jump against the CFD on the same index is -24 to +129 basis points |
| 2025 | Not downloaded |

The switch days were found with the monthly files of `bunqi/OANDA_NAS100USD_US-Nas-100` to December 2024. They serve for
nothing else here.

## Rule, as published

- **Move:** at each half hour, the distance of the price from the 09:30 open. **Usual move:** its average at the same
  time of day over the last 14 sessions that had it, never today.
- **Band:** the higher of today's open and the previous 16:00 close, times 1 + usual move. Below: the lower of the two,
  times 1 - usual move.
- **Session average price:** volume times (high + low + close) / 3 since 09:30.
- **Checks:** 10:00, 10:30 and so on to 15:30, never in between. Long when the price is above the band and above the
  average price. Short when it is below both. Otherwise flat. Flat at 16:00, on half days at 13:00.
- **Size:** one times the capital at the open. No leverage, no volatility sizing.

## Our choices, fixed here

- **Fills:** the price of a check is the last trade before it. The order fills at the first trade one whole minute later.
  The close needs no signal and fills at the first trade of that day from
  16:00 on (13:00 on half days). Without such a trade the run stops. Fills without the minute are shown beside.
- **Contract switch:** the previous close belongs to another contract, so there is no trade that day. The same on 22 July
  2020, whose previous session is missing. These 41 days count as sessions with result zero.
- **Costs:** 1.0 basis point a round trip decides. Half is paid for every unit of position changed, so turning from long to
  short pays a whole round trip. 1.5 points a round trip is shown beside. It is dearer than 1 basis point below an index
  of 15,000. The micro contract exists only since May 2019, so earlier fills are hypothetical.
- **t:** mean of the daily net results over its Newey-West error with 4 lags. Sessions without a trade count as zero. The
  first 14 sessions are out.

## Decision, one run

**PASS** needs all three on the published rule with 1.0 basis point: t of 2.5 or more, a positive mean in 2015-2019, and a
positive mean in 2020-2024. Anything else is a FAIL and closes the rule on this market.

Shown, deciding nothing: the version with the opposite band and no volume, both published in the same paper; longs and
shorts apart; each year; 1.5 points.

## Expected before the run

The paper reports 9.7% a year after its costs, with moves of 7.7%. Adding back its costs (about 0.9%), scaling both by 1.3
for the Nasdaq and paying 1 basis point on 1.8 round trips a day gives about 9.3% with moves of 10%, so t near 2.9 over ten
years. The authors chose their best version on the data they report. If a third of the edge is luck, t is near 1.9 and we
fail. I put the chance of a PASS near one half.

## After it

- **FAIL:** closed. No other band, hour, stop or market is tried in its place.
- **PASS:** a second market outside their sample gets its own protocol first, with the published version that needs no
  volume. The candidate is the German index. 2025-2026 stays sealed.

The run first compares every yearly file with `files.sha256` and stops if one differs.
