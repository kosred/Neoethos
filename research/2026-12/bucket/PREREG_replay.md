# The same decisions at real bid and ask (frozen before any quote is read)

The bucket was right in 53% of its high-confidence moments, worth 0.55 pip before costs at 10/10. The 1 pip of costs was an
assumption. This replaces it by quotes. No decision, side, hour or exit changes, and the result 0 of 126 stays.

| | Fixed |
|---|---|
| Decisions | `ledger.csv`, 2020-04 to 2024-12. `triples_dir10` is primary. `pairs_dir10` is shown apart: at common moments it takes the same side in 3,108 of 3,114, so it is not a second proof |
| Quotes | Dukascopy ticks of EURUSD, bid and ask in order, `expected-value/dukascopy-ticks` on Hugging Face, files 2020_04 to 2024_12 only |
| Entry | first quote at least 1 second after the decision, at most 60 seconds later, else skipped and listed. Longs buy at the ask, shorts sell at the bid |
| Exit | levels counted from the fill. Longs leave at the bid, shorts at the ask. The target fills at its price, the stop at the quote that broke it, the rest at the first quote from 21:00 London on |
| Exits | 10/10 is primary, the other six are shown |
| Commission | round trip 0.30, 0.45 and 0.65 pip. **0.65 decides**, the figure already used in this repository. The owner's own commission is not known yet |

**Order of the comparison.** First the same decisions at the old prices and at the quotes, which gives the cost of the quotes
alone. Then one position at a time: the next decision strictly after the last exit, others are ignored.

**Decision, one run:** PASS if `triples_dir10` at 10/10, one position at a time, after 0.65 pip, has a mean above 0 with t by week of
at least 2.5. Anything else is a FAIL and closes these decisions.

**For an account:** 1% of the equity at risk per trade, months above 0, at 3% or more, mean and worst month. These numbers
describe. They do not decide here.

**Expected, written before:** FAIL. In these 57 months the decisions made 0.41 pip before costs at 10/10 at the old prices. A usual
spread of 0.3 and a commission of 0.65 cost more than twice that, and even 0.30 of commission would leave nothing. What the
run gives for certain is the real cost at these moments.
