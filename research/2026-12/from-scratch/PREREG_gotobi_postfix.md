# Pre-registration: USDJPY after the Tokyo fix (test 1 proposed by Ariadne)

Registered 2026-12-27 and committed before the first run. The code is the last section of `gotobi.py`.

- **Hypothesis:** on Japanese settlement (gotobi) days USDJPY falls after the 09:55 fix by more than on other business days, and the fall pays after costs.
- **Trade:** sell at 09:56, buy back at 10:15 Tokyo.
- **Data:** `kosred/neoethos-data`, release `snapshot-2026-08-09`, `USDJPY.tar` (sha256 `ae9a59e4abb3eb2db24e12da16bbfa72b6cafc636ef027ad903199d990b71f2a`). M1 bid bars with UTC stamps, 2015-07-01 to 2024-12-31. Nothing from 2025 is read.
- **Price:** open of the first M1 bar at or after the time, at most 3 minutes later; otherwise the day is dropped.
- **Days:** weekdays except 31 December to 3 January. A settlement day is the 5th, 10th, ... 30th, moved back to the previous Japanese business day (`holidays` 0.111). The same rule as the earlier correction in `gotobi.py`.
- **Controls:** for each settlement day, the mean of the same trade on the other business days of the same month and weekday; if there is none, on all other business days of that month.
- **Cost:** 1.1 pip per round trip, as in `gotobi.py`. 1.6 and 2.0 pip are reported but do not decide.
- **Decision:** PASS only if all three hold:
  1. mean net profit per settlement day is above zero at 1.1 pip in 2015-2019 and in 2020-2024;
  2. mean (settlement minus control) is above zero in both halves;
  3. the t value of the monthly mean differences over the whole period is at least 2.0.

  Otherwise FAIL and this window is dropped. Any other window is a new registered trial.
- **Trial count:** 1 registered trial. It is not independent of earlier work: `gotobi.py` had already looked at these data with 8 reversal minutes, 7 clock shifts, 4 cost levels and a delayed fill. Its reversal-minute table suggests the fall happens within two minutes of the fix, so this entry may be too late.
- **What a PASS would mean:** a candidate only. The one unseen period left is 2025-2026, which stays sealed until the owner approves a single evaluation.

## Result (first run, after commit 91d463bd)

**FAIL**, 4 of 5 checks met. The whole-period monthly t is 1.8, below 2.0. Full output at the end of `gotobi.log`.

| Period | Days | Net pips at 1.1 | Minus control | Monthly t |
|---|---|---|---|---|
| 2015-2019 | 317 | +0.64 | +0.64 | 0.9 |
| 2020-2024 | 350 | +1.08 | +1.10 | 1.6 |
| All | 667 | +0.87 | +0.88 | 1.8 |

At 2.0 pip the net is -0.03 over the whole period.
