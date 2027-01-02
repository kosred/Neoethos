# Do two Nasdaq feeds agree?

Frozen at `ee4890d9` by Ariadne's review 6525214082 in PR #62, and run once to the end on 28 December 2026. Result: **eight limits
met, the two on the yearly mean missed**, see `results_feed.txt`. The text below is unchanged since the freeze.

## Question

The band rule passed on one feed of the Nasdaq future that nobody had checked (`PREREG_band.md`). Before the CFD files of
the same uploader serve for other markets: does the rule see the same prices, take the same sides and get the same daily
results on both? OANDA derives its index prices from the futures, so agreement shows consistency, not truth. **It says
nothing about whether the rule earns money**, and the run prints no result of the CFD on its own.

## The CFD files

`bunqi/OANDA_NAS100USD_US-Nas-100` on Hugging Face, 120 monthly files of one-minute candles, January 2015 to December 2024,
hashes in `cfd.sha256`. No licence is stated, so no price goes into this repository. Known before the comparison, because the
files served to date the contract changes:

| Point | Finding |
|---|---|
| Quote side | **Not stated.** OANDA's interface gives the middle of bid and ask unless asked otherwise. We cannot verify it. A constant half spread cancels out of moves, a changing one does not |
| Smoothing | None. A smoothed candle would open at the close before it. That happens in 5% to 32% of the minutes, depending on the year |
| Rows | 3,448,644, no double stamps, no impossible candle, steps of 0.1, stamps in UTC at the start of the minute |
| Cash hours | No session is empty. 15 of 2,516 have less than 99% of their minutes, 3 less than 90%: 31 December 2015, 18 May 2020, 4 May 2022 |
| Volume | Number of price updates, not contracts. Not used |

## What is compared

- **Rule:** opposite band, no volume, order one whole minute after the check, 1x. The code is `plan` and `play` of `band.py`.
  The future must first give back its 2,501 frozen rows of `daily.csv`.
- **Sessions:** the frozen calendar and the same 41 days left out. 21 July 2020 is missing in the future and is dropped from both.
- **Histories:** each feed has its own previous close and its own 14 sessions.
- **A price counts** at a check when its bar is from one of the two minutes before it. A fill counts when it comes at most one
  minute late. The same for the day's open, the previous close and the exit.
- **How far a missing price reaches.** It spoils its own check. It enters the usual move of the next 14 sessions at that time
  of day, so their side is not known either. A side that is only carried on rests on the checks before it: it is known again
  at the first check with the price outside the band. A missing fill does not touch the side.
- **Before pairing:** all scheduled checks stay in the denominator. Counted for each feed apart: checks without their own input,
  checks that rest on an older missing one, days without an exit.
- **Usable day:** in both feeds every side is known, every fill and the exit are there. Only such days enter the daily numbers.

- **A day whose feed ends early**, with a position open, has no result in that feed. It is not usable and its fields stay empty.

**First start, 28 December 2026, at `3a73c912`: stopped without a score.** The future gave back its 2,501 rows, then the accounting
refused a CFD day with an open position and no trade after the close. From the time stamps alone: on 31 December 2015 the CFD ends at
14:00 New York, and on 23 March 2020 its first bar after the close is at 16:02. No side, move or result of the CFD was printed or
looked at. The line above is the only change of the rule. The limits are the same.

## Limits, all together

| Measure | Limit |
|---|---|
| Distance of the two moves from the open, at the checks | median at most 2 basis points, 99% at most 10 |
| Same side, all checks with both sides known | at least 97% |
| Same side, where either has a position | at least 95% |
| Correlation of the daily results before costs | at least 0.98 |
| Slope of the CFD's daily results on the future's | 0.95 to 1.05, both ends included |
| Difference of the yearly mean, whole period, all usable days | at most 1 percentage point |
| The same **in every single year**, all usable days. A scheduled year without a usable day fails | at most 1 |
| Checks with a missing input of their own, in either feed. A missing exit counts against every check of its day | at most 0.5% |
| Checks resting on an older missing one, in either feed | at most 5% |

Shown, deciding nothing: the difference of each year on days when both took equal sides, turnover, usable days by year, active
checks and how many of them agree.

**What to expect of the yearly limit.** 60 copies of one invented market, two years each, noise of 0.4 points on 10,000, one draw
a minute for all four prices (`python3 feed.py copies`, reproduced by Ariadne):

| | Values | Middle | 95% | Most | Above 1 point | Above 3 |
|---|---|---|---|---|---|---|
| yearly gap, all days | 120 | 0.8538 | 2.0522 | 3.2388 | 49 | 2 |
| daily correlation | 60 | 0.9917 | | least 0.9808 | | |
| yearly gap, equal sides | 120 | 0.0521 | 0.1302 | 0.2151 | 0 | 0 |

One check just inside or outside the band moves a whole year by a point or more, so this limit can fail with nothing wrong in
the prices. It stays, at Ariadne's request, because a feed that trades differently is a different test, whatever the reason. The
gap on days with equal sides shows which of the two it was. **My forecast: all other limits hold, this one more likely fails.**

## Outcome

- **All limits met:** the CFD files of this uploader may be proposed for other markets, for the version without volume only.
- **Any limit missed:** they may not, until the reason is known. If only the yearly limit is missed and the gap on days with equal
  sides is small, the reason is the edge of the band, and that alone does not show faulty prices. The PASS on the future then
  stays unconfirmed by a second feed, neither better nor worse than before.

One run. Published without prices: `feed_daily.csv`, relative results of both feeds, and `feed_checks.csv`, for every check the two
sides, the distance of the moves and what was missing in which feed. The run reads both files back and stops if they do not give
the printed scores again.

## Checked on invented prices

A good copy passes. Six faults fail: five minutes late, every move halved, prices that stand still, quarters of an hour without
a quote, prices that never move, a false gap every other day. A missing 10:00 price is followed by hand through the same day
and the next 14 sessions, on 40 days. The run with files is played on invented prices: it gives back its frozen rows and refuses a
lost row, two rows changed round, a changed number and a lost CFD day. The published sides are compared with the plans of both
feeds, longs, shorts and flat checks. A long written as a short, flags written over the sides, a turned flag and a rounded gap are refused.
