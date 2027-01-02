"""What is a prop challenge worth with no edge at all? Simulation, no market data.

Rules of a 2-step 10,000 challenge (12/2026): +10%, then +5%, -10% from the start
ends it at any time, -5% in a day ends it. Fee 89 euros, returned with the first
payout. Reward 80%. One trade a day, stop S pips, target 2S, so a coin-flip market
wins one in three. Costs 1.65 pips a trade (positive_control.rs).
A funded account asks for a payout at +G% and starts again from 10,000.
Not modelled: refused payouts, rule changes, minimum days, tax, slippage on gaps.
"""
import numpy as np

FEE, SIZE, SPLIT, COST = 89.0, 10_000.0, 0.80, 1.65
PATHS, DAYS_FUNDED, DAYS_PHASE = 200_000, 500, 1_000
rng = np.random.default_rng(1)


def phase(goal, risk, win, cost):
    """Share that reaches `goal` before -10%, and the mean number of days."""
    balance, live, passed, days = np.zeros(PATHS), np.ones(PATHS, bool), np.zeros(PATHS, bool), 0
    for _ in range(DAYS_PHASE):
        n = live.sum()
        if n == 0:
            break
        days += n
        balance[live] += risk * (np.where(rng.random(n) < win, 2.0, -1.0) - cost)
        passed |= live & (balance >= goal)
        live &= (balance < goal) & (balance > -10 + 1e-9)
    return passed.mean(), days / PATHS


def funded(goal, risk, win, cost):
    """Euros paid out per funded account over DAYS_FUNDED days, and the share never paid."""
    balance, live, paid = np.zeros(PATHS), np.ones(PATHS, bool), np.zeros(PATHS)
    for _ in range(DAYS_FUNDED):
        n = live.sum()
        balance[live] += risk * (np.where(rng.random(n) < win, 2.0, -1.0) - cost)
        due = live & (balance >= goal)
        paid[due] += SPLIT * SIZE * balance[due] / 100 + FEE * (paid[due] == 0)
        balance[due] = 0
        live &= balance > -10 + 1e-9
    return paid


print("stop  risk  edge/trade | pass 1  pass 2  both | days | paid if funded | value of one 89-euro try | tries that lose the fee")
for stop in (20, 60):
    cost = COST / stop
    for risk in (0.5, 1.0, 2.0):
        for edge in (0.0, 0.05, 0.10):  # mean result per trade before costs, in units of the risk
            win = (1 + edge) / 3
            p1, d1 = phase(10, risk, win, cost)
            p2, d2 = phase(5, risk, win, cost)
            paid = funded(4, risk, win, cost)
            value = p1 * p2 * paid.mean() - FEE
            lose = 1 - p1 * p2 * (paid > 0).mean()
            print(
                f"{stop:4d} {risk:4.1f}%  {edge:+.2f}R {'(net %+.2fR)' % (edge - cost)} | {p1:5.0%} {p2:6.0%} {p1 * p2:6.0%} | {d1 + p1 * d2:4.0f} | "
                f"{paid.mean():8.0f}       | {value:+8.0f}                 | {lose:4.0%}"
            )
