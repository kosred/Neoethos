# The same decisions at real bid and ask (frozen before any quote is read)

The bucket was right in 53% of its high-confidence moments, worth 0.55 pip before costs at 10/10. The 1 pip of costs was an
assumption. This replaces it by quotes. No decision, side, hour or exit changes, and the result 0 of 126 stays.

| | Fixed |
|---|---|
| Decisions | `ledger.csv`, 2020-04 to 2024-12. `triples_dir10` is primary. `pairs_dir10` is shown apart: at common moments it takes the same side in 3,108 of 3,114, so it is not a second proof |
| Quotes | Dukascopy ticks of EURUSD, bid and ask in order, `expected-value/dukascopy-ticks` on Hugging Face, files 2020_04 to 2024_12 only |
| Entry | first quote 1 to 60 seconds after the decision, both included, else no entry, and listed. Longs buy at the ask, shorts sell at the bid |
| Exit | levels counted from the fill. Longs leave at the bid, shorts at the ask. The target fills at its price, the stop at the quote that broke it, the rest at the first quote from 21:00 London on |
| Open trade | a trade without a later quote is unresolved, not skipped, and blocks the verdict |
| Exits | 10/10 is primary, the other six are shown |
| Commission | round trip 0.30, 0.45 and 0.65 pip. **0.65 decides**, the figure already used in this repository. The owner's own commission is not known yet |

**Order of the comparison.** First the same decisions at the old prices and at the quotes, which shows
spread, delay and changed paths together. Then one position at a time: the next decision strictly after the time of the last
exit, to the microsecond, others are ignored. Decisions are matched for each exit apart.

**Decision, one run:** PASS if `triples_dir10` at 10/10, one position at a time, after 0.65 pip, has a mean above 0 with t by week of
at least 2.5. Anything else is a FAIL and closes these decisions.

**For an account:** 1% of the equity at risk per trade: months below 3%, below 0 and without trades, mean, best and worst.
This is apart from the verdict above. Ariadne reports the owner's rule that one complete month below 3% rejects a strategy as
a business, so the count of such months stands beside every result.

**Expected, written before:** FAIL. In these 57 months the decisions made 0.41 pip before costs at 10/10 at the old prices. A usual
spread of 0.3 and a commission of 0.65 cost more than twice that, and even 0.30 of commission would leave nothing. What the
run gives for certain is the real cost at these moments.

**Corrected before any quote was read (Ariadne's review 6527845395):** the entry window, the exact time of an exit, unresolved trades.

**Result, 28 December 2026: FAIL**, `replay.txt`, every fill in `replay.csv`. The guard against missing or swapped rows (review
6527876007) was added after the run and before the result was read. It accepts the file.
