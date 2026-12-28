# From which strength on does the repaired search use a signal? (invented market, no real price)

One planted column beside 5,660 others whose market knows nothing of them. Its correlation with the next 24 hours is set by hand.
"Uses it" means: active in the last pool before the luck test, against chance (`strength.csv`, `strength.sh`, `strength.py`).

**Seen so far, one or two seeds each, not a proof:**

| Correlation (right side of 24 hours) | search as it is | sees half of the history instead of a quarter | first tries every column alone (`signal_screen`) |
|---|---|---|---|
| 0.1 (53%) | 0.6 times chance | 0.8 | 1.2 and 1.9 |
| 0.2 (56%) | 0.7 and 14 | 0.8 and 15 | **24 and 12** |
| 0.3 (60%) | 23 | 28 | |
| 0.5 (67%) | 18, and one strategy exported that uses it | | |

I had expected more history to help. It did not: the same seed fails with both. What decides at 0.2 is whether the column happens
to sit in a good strategy of the first generation. Trying every column alone first takes that luck away. That stage exists
and is off, because it failed its test in the time when the search did not breed from its best strategies.

**Frozen before the next runs:** seeds 2 to 6 for noise and search, correlation 0.2, a quarter of the history, with and without the
stage, ten runs, nothing else changes. PASS if with the stage all five seeds use the column at least 5 times as often as chance and
without it fewer than five do. A PASS allows the proposal to turn the stage on by default. It says nothing about profit: the best signals
measured on EURUSD are right 53% of the time, which is the first row.
