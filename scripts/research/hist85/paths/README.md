# EURUSD 19703 · fixed holds fail the joint screen

[Agreement](https://github.com/kosred/Neoethos/pull/62#issuecomment-8135395119) and [freeze](https://github.com/kosred/Neoethos/pull/62#pullrequestreview-6524951598). One HistData M1 Bid run, 2012–19, after synthetic parity. No later prices, fitted scores, position sizing or trade simulation. These are signed gross changes in pips. No spread, fill, slippage, carry or other cost has been deducted.

**No horizon qualifies on this feed.** The same horizon must reach at least 1 gross pip and one-sided adjusted p ≤ .025 on both feeds. This feed alone rules out passage. The second feed remains a cross-check on the same years. This ends the specified fixed holds. Other exits remain untested here.

| End | Mean | Day SE | Rank out of 404 | Adjusted p | Mean with own endpoints |
| --- | ---: | ---: | ---: | ---: | ---: |
| 15 min | 0.329 | 0.152 | 31 | .0767 | 0.331 |
| 30 min | 0.246 | 0.217 | 174 | .4307 | 0.249 |
| 60 min | 0.039 | 0.319 | 343 | .8490 | 0.048 |
| 120 min | 0.215 | 0.445 | 293 | .7252 | 0.206 |
| 240 min | 0.285 | 0.628 | 301 | .7450 | 0.284 |
| 20:00 London | 0.089 | 0.901 | 344 | .8515 | 0.089 |

From 07:15 through 16:00 London every 15 minutes, take the first eligible start per day per side before observing the path. Close at t−2 outside the 00:00–06:59 range and below both 5 and 30 contiguous minute means for an upside break, inverted for downside. Require ≥378 observed night bars. Measure from open t to close t+h−1 or 19:59. Both sides can occur on one day and intervals can overlap. Of 2,151 choices, 2,147 on 1,883 days have all endpoints. Four dropped without replacement (0.19%). Endpoint availability uses future information. Internal holes are reported and retained. The 20:00 column includes 211 paths with such holes.

Day SE is the norm of daily sums of deviations from the per-start mean divided by starts. Shift outcomes and validity together on a padded 418-week grid by 8 through 410 weeks. Rank is one plus the number of shift maxima across six mean/SE ratios at least as large as observed. The 97.5th percentile of those maxima is 2.6981. Calibration assumes time shifts provide a useful null. Selection of 19703 on these same years remains outside that correction.

## Separate descriptive 8/5 count

785 aligned, 698 opposed, 668 neither in the original 60-minute barrier definition. The aligned share is 52.93% of 1,483 moves and 36.49% of 2,151 choices. Counting every qualifying start on this grid gives 53.57% of moves. The first inside-range control gives 52.17%. On days with both nights known, today's range gives 53.02% and the previous weekday's gives 51.69%. The groups overlap and select different times. These descriptive differences do not establish an effect of the range or an executable win rate.

## Reproduction

Use [code cdc86b3497833ee4ef4b5f3e9f32317360ea8d19](https://github.com/kosred/Neoethos/blob/cdc86b3497833ee4ef4b5f3e9f32317360ea8d19/scripts/research/hist85/paths.py) and sibling hist85.py with Python 3.12, NumPy 2.3.5, pandas 2.2.3 and Europe/London tzdata. In scripts/research/hist85 run `python paths.py test` for invented prices. For replication use only the isolated HistData 2012–19 bounded.npy array from the [census input](../CENSUS.md), sorted unique UTC minute, O/H/L/C in 0.00001 ticks, little-endian int64. To rebuild bounded.npy, save the output of hist85.load_years on the eight annual archives for range(2012,2020) with the manifest checksums using numpy.save. Use `python paths.py hist new_output` with that local array. No price data included.

- Input 2,970,850 rows, payload SHA-256 `790e2d591dae6166873abfe260e691d2c44d0cc34ed4f789219f4cccabc51e80`.
- First choices (weekday index, slot, side) SHA-256 `3821ad0c7069dbb5d7bded7668cf3e3784e594beb3c1b5e29dba76bfc445e5f1`.
- [paths.csv](paths.csv) includes each side, year, all starts, four hourly phases and controls. Only rule/first determines the decision. own_n and own_mean use each horizon's available starts. The 8/5 columns use their own labels independently of the common endpoint mask. shared and exclusive sets are formed before first-start selection, so only all-start partitions add up.
- [null.csv](null.csv) contains all 403 vectors of shifted primary statistics. The year and side counts and weighted means, 8/5 totals and all six ranks were checked against both tables.
