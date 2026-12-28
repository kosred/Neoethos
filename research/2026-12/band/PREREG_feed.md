# Do two Nasdaq feeds agree? (draft, nothing has been run)

Agreed in outline in PR #62, review 6525112757. It becomes final when both of us name the commit there.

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
- **Usable check:** in both feeds the last price before the check is from one of the two minutes before it, and the first
  trade for the fill comes at most one minute late. The same holds for the day's open, the previous close and the exit. A
  check without all of these is counted as not usable **before** anything is paired.
- **Usable day:** all its checks are usable. Only such days enter the daily numbers. The others are counted and listed.

## Limits, all together

| Measure | Limit |
|---|---|
| Distance of the two moves from the open, at the checks | median at most 2 basis points, 99% at most 10 |
| Same side, all usable checks | at least 97% |
| Same side, where either has a position | at least 95% |
| Correlation of the daily results before costs | at least 0.98 |
| Size of the CFD's daily results against the future's (slope) | 0.95 to 1.05 |
| Difference of the yearly mean, whole period | at most 1.0 percentage point |
| The same, in the worst single year | at most 3.0 |
| Checks not usable | at most 0.5% |

**Why not 1.0 point in every year:** 60 copies of an invented market, each with only 0.4 points of noise on 10,000, had a daily
correlation of 0.98 to 1.00 with the original. A single year still differed by more than 1 point in 30% of the cases, and by
more than 3 in 0.8%. Ten years would then fail almost always, with nothing wrong in the feed. One check that falls just inside
or outside the band is enough.

## Outcome

- **Agree:** the CFD files of this uploader may be proposed for other markets, for the version without volume only.
- **Do not agree:** we look for the reason before any other use, and the PASS on the future stays unconfirmed by a second feed.

One run. Every daily row of both feeds is published as a relative result, without prices.

## Checked on invented prices

A good copy passes. Six faults fail: five minutes late, every move halved, prices that stand still, quarters of an hour without
a quote, prices that never move, a false gap every other day.
