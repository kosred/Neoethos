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

**Corrected after Ariadne's review 6533718845:**

- The table mixes calendars: old buckets exist only late in the ten years, and one moment counts many times. On the same moments of 2020 to
  2024, each once per age (`fixed_same.txt`), `triples_dir10` still falls: 52.8, 52.1, 51.2, 51.4, 49.8, 50.2%. But where a young and an
  old bucket speak at the same moment, the young one is better by only 0.9 points (t 1.3), for `pairs_dir10` by 0.2 (t 0.2). I had written
  that the steady fall shows more than luck. **That is not shown.**
- 62 of 107 months has a chance of 6.1% with a fair coin, 63 of 4.1%. So 63, not 62, is the line for 5%.
- "Exactly" meant votes equal to 1e-9. For January 2016 the export now also finds the same activations of all 200 strategies and the same 50
  high-confidence decisions in the 273 hours of that month. For the other 107 buckets only the votes were compared.
- It fails the older line of t 3.5 as well.

`fixed_2016_01_rules.csv` and `fixed_2016_01_hours.csv`: the constants of that bucket and what it said at every moment to the end of 2024, without prices.
