# Does an earlier entry rescue the decisions? (frozen before the run)

The replay (`PREREG_replay.md`, FAIL) entered at the first quote one second after the full hour. The question is whether that
second destroyed the signal, or whether the signal is smaller than its costs. The design is Ariadne's (review 6528135844):
entry apart from continuation, on the same decisions, then one position at a time. Nothing else changes: same `ledger.csv`,
same 57 months, same quotes, same exits, same commissions. The months are already seen, so no result here can prove an edge.

| | Fixed |
|---|---|
| When the vote is ready | The limits of all conditions are fixed on the first of the month. Only the last bar is missing, and it is closed for certain at the first quote at or after the full hour. No quote before that one is used for an entry |
| `frozen` | first quote 1 to 60 seconds after the hour, as in the replay |
| `standing` | the order arrives 100 ms after the confirming quote and gets the quote that stands then: the kindest fill possible |
| `next` | the same order gets the first quote after its arrival: the strict fill. The truth lies between the two |
| Missing quotes | an entry quote later than 60 seconds after the hour is no entry. A decision counts only when all three entries have a price. Those left out are listed |
| Fridays | the trade closes at the first quote from 21:00 London on, on Fridays from 16:55 New York on if that is earlier. Both are known before the week begins. It applies to all three |
| Exits | 10/10 and 10/20 |
| Shown | mean before commission, paired difference with t by week, changed paths, what follows after +10, the months of an account at 1% risk |

**Check of the run itself:** the first entry with the old Friday rule must reproduce path, pips and exit time of every fill of
`replay.csv`, or the run stops.

**Decision, one run:** `triples_dir10` at 10/10, `standing`, one position at a time, after 0.65 pip: ALIVE with a mean above 0 and
t by week of at least 2.5, else CLOSED: speed is then not what is missing. ALIVE would only earn a test on data nobody has read.
The rule that no complete month may stay below 3% stands beside it, as before.

**Kind to speed on purpose:** the bars and the quotes come from two sources. If the clock of the bars runs a little ahead of the
clock of the quotes, the two early entries know something they could not know. So a CLOSED is firm and an ALIVE would not be.

**Expected, written before:** CLOSED. For a price without direction every pair of stop and target loses exactly the spread, 0.31 pip
here. The signal was worth 0.42 at the old prices, so about 0.1 is the most that speed can leave before commission. The replay had
-0.04.

**Result, 28 December 2026: CLOSED**, one run of `49729a3b`, `latency.txt`, every fill in `latency.csv`. The check held: all 6,230
decisions at both exits reproduced `replay.csv`.

| `triples_dir10`, same 3,136 decisions | 1 second | 0.1 s, kindest | 0.1 s, strict |
|---|---|---|---|
| 10/10 before commission | -0.05 | +0.08 | +0.05 |
| 10/20 before commission | +0.27 | +0.31 | +0.30 |
| 10/10 one at a time after 0.65 | -0.64 | **-0.50 (t -2.7)** | -0.53 |
| 10/10 one at a time after 0.30 | -0.29 | -0.15 | -0.18 |
| complete months below 3%, of 57, 10/10 and 10/20 | 49, 38 | 47, 36 | 48, 37 |

The second does cost something: 0.10 to 0.13 pip at 10/10 (t 2.3 to 2.9), 0.03 at 10/20. That is a fifth of the commission. After
+10 the trades of 10/20 behave alike in all three: 60% go on to +20, 24 to 25% turn to the stop, the rest ends by time.
`pairs_dir10` says the same.
