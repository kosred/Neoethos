# A bucket that is never renewed (frozen before the run)

Ariadne reports that the owner now wants a bot of fixed rules, made from what the search on EURUSD already found, without learning and
without a new search (review 6533660950). So: does a bucket keep its direction when it is left alone?

| | Fixed |
|---|---|
| Left as in its first month | the 200 strategies, the numbers behind "high" and "low", sides, weights, the cut for the top fifth of confidence |
| Main case | the bucket of January 2016, the first one that was judged, `triples_dir10` with votes `all`, on February 2016 to December 2024. Chosen by its date |
| Shown beside it | every one of the 108 buckets left alone from its own month on, by its age. One bucket is one draw, the 108 together show how fast a bucket ages |
| Check of the run | each frozen bucket must first give exactly the saved votes of its own month, or the run stops |

**Decision, one run:** the bucket of January 2016 PERSISTS with a direction above 50% and t by week of at least 2.5, else not. Ariadne's
count of months with more right than wrong is shown. 54 of 107 is what a coin gives every second time, 62 would be needed for
5% of luck, so it does not decide.

**Seen months, one pair.** A bucket renewed every month was right in 53.1% here and did not pay, and the same recipe did not repeat on four
other pairs. So PERSISTS would not make a bot. **Expected:** 50 to 51%, and the older the bucket, the nearer to 50.

**Result, 28 December 2026: DOES NOT PERSIST**, one run of `b399cac9`, `fixed.txt`. The bucket of January 2016 left alone: 50.6% of 4,280 (t 0.7),
55 of 107 months with more right than wrong, -0.85 pip per trade at 10/10 after 1 pip. All 108 buckets repeated their own month exactly.

| age of the bucket | own month | 1-3 | 4-6 | 7-12 | 13-24 | 25-48 | older |
|---|---|---|---|---|---|---|---|
| `triples_dir10` right | 53.1% | 52.7% | 52.1% | 51.4% | 50.7% | 50.0% | 50.1% |
| `pairs_dir10` right | 52.5% | 52.8% | 52.8% | 51.8% | 51.1% | 50.2% | 50.3% |

What the search finds on EURUSD wears off within about a year. The steady fall also says that it was not only luck: a lucky rule would
stand at 50% from its first month on. But it never reached the 53 to 54% that the costs ask for.
