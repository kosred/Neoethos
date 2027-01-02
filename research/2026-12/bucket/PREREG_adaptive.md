# Stops and targets that follow the market's movement (the owner's question, frozen before the run)

The same decisions of `ledger.csv` at real bid and ask, 2020-04 to 2024-12, entry 0.1 s after the close of the bar (`standing` in
`PREREG_latency.md`, the kindest), same end of the day and Friday. Only stop and target change. The unit is the average H1 range
of the last 24 closed bars.

| Rule | Stop | Target |
|---|---|---|
| 1:2, the main one | 1 unit | 2 units |
| 1:1 | 1 | 1 |
| 1:2, close stop | 0.5 | 1 |
| 1:1, far | 2 | 2 |
| trailing | 1 unit behind the best price | none |
| 1:2, to the entry | 1, moved to the entry once 1 unit ahead | 2 |

**Measure:** profit per trade in units of its own risk, because an account sizes by the stop. One position at a time, t by week. All
six are shown with won and lost trades, days, weeks and months, after 0.30 and 0.65 pip of commission.

**Decision, one run:** a rule is ALIVE when `triples_dir10` after 0.65 is above 0 with t of at least 2.7 (six tries). These months are read, so
ALIVE would earn a test on other forex pairs and nothing more. **Expected, written before:** none. A stop and a target choose how
often and how much one wins, and a price without direction gives the same loss, the costs, for each of them. What can help is
that a farther target pays the same commission for a longer ride on a small advantage.
