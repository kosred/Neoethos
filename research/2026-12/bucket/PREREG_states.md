# The owner's common bucket: strategies for every situation, exits from the indicators (frozen before the run)

His idea, 28 December: no strategy lasts, and none fits every market. One common bucket should hold strategies for a climbing, a falling and a
sideways market and for the hours of the day. Each wakes up by itself when its situation is there. Stop and target come from the
indicators, not from fixed pips and not from ATR.

**A. The searches that are done.** How often were their votes right in each situation? Six: with the trend, against it or sideways, in a
lively or a quiet market. The best one for `triples_dir10`, top 20% of confidence, on EURUSD, GBPUSD and USDJPY is judged on AUDUSD and
USDCAD: HOLDS with t by week of at least 2, else not.

**B. The common bucket.**

| | Fixed |
|---|---|
| Pairs | NZDUSD and USDCHF, from July 2015. No bucket search has read them |
| Situation | climbing or falling: the price moved more than one usual day range in five trading days. Else sideways |
| Search | for each situation its own, only from its own hours of the 36 months before. All indicators at M3, M5, M15, H1, and four more columns: hour, weekday, move of five days, speed of the market |
| Bucket | up to 200 strategies per situation, 600 together, new each month. A strategy votes only in its situation and when all its conditions hold |
| Unit of the search, hours, end of the day | as in `PREREG_pairs.md` |
| Stop and target | the lines of all indicators that live at the price (526 on each chart). Buy: stop where 75% of the lines below are nearer, target where 90% of the lines above are nearer, at least 5 pips. Sales mirrored |
| Searched, judged | July 2018 to 2024, judged from July 2019 |
| Costs | usual spread 0.6 (NZDUSD) and 0.5 (USDCHF) and 6.5 dollars a lot |

**Decisions, one run each, both pairs together, `triples_dir10`, votes `all`, top 20% of confidence:**

1. Direction (first of + or - one unit) above 50% with t by week of at least 2.5: REPEATS, else not.
2. One position at a time with the exits above, after costs, in units of the risk: PAYS above 0 with t of at least 2, NOT PROVEN above 0 with
   less, else DOES NOT PAY. If it is above 0, NZDUSD is filled again at real bid and ask.

Target at 75% of the lines, `pairs_dir10`, and the same exits on the read decisions of EURUSD, GBPUSD, USDJPY, AUDUSD are shown where the tables
still exist and decide nothing.

**Checked before:** without situations the search gives EURUSD January 2016 bit for bit as before. A planted column that is right 65% of
the time while the market climbs, just as wrong while it falls and noise sideways is found by the search with situations.

**Its price, said before:** a situation has a third of the hours. So its search sees only stronger signals, and luck reaches higher. A
planted signal of 60% that spoke in 15% of the hours was not found. **Expected:** 50 to 52% and no money.

**While it ran, before any vote was read:** on NZDUSD the engine stopped at one M5 block, because the indicator `vidya` divided by zero at bar 661 of its
warm-up. That block now starts 1,000 bars later, 9,000 bars of warm-up remain (`build.sh`).

**Changed on 28 December, 20:40, before any vote was read:** GBPUSD takes the place of NZDUSD. The owner does not trade NZDUSD and would not
accept a result from it, and its costs are the highest of all pairs here, 12 to 16% of a unit in most years. NZDUSD stopped after about 25 of 78
months, unread. GBPUSD was read by the ordinary search (`PREREG_pairs.md`), not by this one. Spread 0.5 pip. The rules and the months stay.
