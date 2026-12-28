# EURUSD 8/5 • explicit rules, 2012–19

One descriptive HistData M1 Bid count. [Protocol](https://github.com/kosred/Neoethos/pull/62#pullrequestreview-6524783364) and [final changes and input fingerprint](https://github.com/kosred/Neoethos/pull/62#pullrequestreview-6524829174). Code frozen at eef37a9d9dd41bec37ee2bb65820d9889aa24629. No fitting, transactions or cost assumptions. All percentages below refer to direction **conditional on a move** unless stated otherwise. The 60-minute windows start 15 minutes apart, so counts overlap.

The [other feed](https://github.com/kosred/Neoethos/blob/1560957ff211b24545082a1aea52cd32a8b1bb23/research/2026-12/rules/pairs_ours.csv) and HistData describe the same years. This comparison checks sensitivity to quotes. Both may contain the same faults. The period was explored before. The findings need a separate time sample.

## A dip while still outside the night range

Read the upward condition below and reverse all inequalities for down. C is the close of the minute stamped t−2. Compare C against the observed London 00:00–06:59 high (at least 378 bars) and the simple means of the most recent 5 and 30 one-minute closes. A start needs only the conditions in its rule. A move requires +8 before −5 pips in an hour or its mirror. Neither includes timeouts and paths stopped both ways.

| Condition | ID and orientation | HistData | Other |
|---|---|---:|---:|
| Above night high | 19683 | 51.20% | 51.25% |
| Below both averages, no night condition | 10 reversed | 51.26% | 51.16% |
| Above night high and below 5-minute average | 19685 | 52.60% | 52.68% |
| Above night high and below both averages | 19703 | **53.45%** | **53.63%** |
| Above night high and above both averages | 19693 | 49.74% | 49.71% |

ID 19703 has 5,995 aligned, 5,222 opposite and 5,619 neither across 16,836 HistData starts on 1,975 days. Aligned outcomes account for **35.61% of all its starts**. Long and short halves respectively have 2,813/5,344 and 3,182/5,873 aligned moves. Other feed totals are 5,935, 5,132 and 5,911. Adding conditions changes which starts are counted. The table cannot establish incremental causation.

| Year | HistData aligned | Opposite | Neither | Aligned among moves | Other feed among moves |
|---|---:|---:|---:|---:|---:|
| 2012 | 795 | 685 | 604 | 53.72% | 53.05% |
| 2013 | 801 | 643 | 639 | 55.47% | 55.20% |
| 2014 | 661 | 563 | 910 | 54.00% | 55.41% |
| 2015 | 850 | 789 | 541 | 51.86% | 52.51% |
| 2016 | 755 | 696 | 630 | 52.03% | 52.59% |
| 2017 | 766 | 682 | 666 | 52.90% | 52.91% |
| 2018 | 836 | 731 | 690 | 53.35% | 52.66% |
| 2019 | 531 | 433 | 939 | 55.08% | 55.97% |

## Search controls

The largest share among supported HistData primary pairs is 544/1,009 (53.91%, ID 99873 reversed). It fails the maximum-share check. The largest count-scaled imbalance is ID 196836 (above night high and 4h close, below SMA15), 8,262/15,569 vs 8,070/15,260 on the other feed. This differs from the other feed's largest z, ID 19703. Both IDs exceed the z cutoff on both feeds. The z score ranks imbalances and does not assume independent observations for inference. The shift comparisons rely on approximate exchangeability across weeks and cannot remove every time effect.

For 992 primary directional pairs require 400 moves per feed, recalculated for each shift. For each of two statistics separately, count family maxima at least as large in shifts 8–410 inclusive. Add one, divide by 404 and compare to .025. No primary share passed on either feed. The z comparison passes for 140 HistData pairs and 129 other pairs. All 129 have the same direction here, 112 also pass here. The other 17 and 28 HistData-only passes are in [cross.csv](cross.csv). Many rules overlap or imply one another. Each feed has 22 pairs below support. The other 64 primary rows only encode activity.

[Controls](controls.csv) compare rising vs falling absolute travel within weekday, London slot, trend sign and prior 60-bar high-low range rounded down to whole pips. Weights are the smaller group count per common stratum. Among moves the 16 changes in trend-following frequency span −1.20 to +1.17 percentage points. No consistent direction. This is a descriptive comparison, separate from the 252 unmatched contrasts.

## Reproduction

Use Python 3.11+, NumPy, pandas and system tzdata alongside hist85.py and rule_counts.py. Run `python census.py test` for fixtures. For full tables from the supplied compressed daily counts run `python census.py expand days.txt tables`. This reconstructs all raw halves and distinct-day unions for every year plus the aggregate in separate main and deep CSVs. The archive has no prices or within-day ordering. Its SHA-256 is `5d5448fdbb767845d7d7604d3e2ebe7f6b2f536d32a829bdd4856c08d8bec803`. Expanded deep-all.csv SHA-256 is `10d9e458d3a619602b72e84c04ca42be9ffa069125e35bf6d383cc2339f3f2fa`.

Full reproduction including shift maxima and controls uses `python census.py count /path/to/annual-zips new_folder` with only isolated 2012.zip through 2019.zip per manifest. [main-all.csv](main-all.csv) retains both halves, with the self-mirror counted once. [ranks.csv](ranks.csv) gives numerator over 404. Ignore rankings where supported=0. [shifts.csv](shifts.csv) lists every null maximum. The 4–12 fact family is descriptive only.

```
HistData EURUSD M1 Bid 2012-19 790e2d591dae6166873abfe260e691d2c44d0cc34ed4f789219f4cccabc51e80
starts 100176 unresolved 795 gap 1258 tie 214
up 33150 down 33519 neither 32712
nights <378 21 partial accepted 1095 full 971
missing facts among resolved [183, 527, 1014, 2028, 223, 557, 1042, 2054, 414, 414, 824, 351]
neutral facts among resolved [606, 95, 32, 17, 2512, 1049, 649, 363, 78, 37702, 134, 212]
supported 970 of 992 directional pairs
distance max 0.03914767 null97.5 0.05991519 p 115/404 id 99873 mirror 139239 with 465 against 544 passing 0
z max 7.65372779 null97.5 4.47468145 p 1/404 id 196836 mirror 393663 with 8262 against 7307 passing 140
All raw counts and union days reproduced from compressed counts.
```
