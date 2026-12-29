"""The map itself: what the orders that must be given at the three fixes do to each currency, and which stretch of the day is worth a trade because of it.
Used by flow_map.py (research) and flow_demo.py (a demo account). Prices are logarithms times 10,000, on a grid of five minutes since 2000 (UTC)."""
import holidays
import numpy as np
import pandas as pd

from open_calendar import month_ends, open_days, settlement_days

LEGS = {"EUR": "EURUSD", "GBP": "GBPUSD", "AUD": "AUDUSD", "NZD": "NZDUSD", "JPY": "USDJPY", "CHF": "USDCHF", "CAD": "USDCAD"}
PLACES = {"Tokyo": ("Asia/Tokyo", 9 * 60, 16 * 60), "Frankfurt": ("Europe/London", 11 * 60, 13 * 60 + 30), "London": ("Europe/London", 15 * 60, 18 * 60)}  # minutes of the clock
FIX = 16 * 60  # what ends at the London fix leaves two minutes later: its window closes at 16:02:30, and then the price turns
# Round trip in basis points: median spread at these hours in 2016 to 2024 and 6.5 dollars per lot. Only pairs with real quotes are traded
COST = {"EURUSD": 0.85, "GBPUSD": 1.15, "AUDUSD": 2.35, "NZDUSD": 2.6, "USDJPY": 1.05, "EURJPY": 1.4, "GBPJPY": 1.7, "AUDJPY": 1.75, "CHFJPY": 2.0}
SHORTEST, LONGEST, STOP = 3, 24, 2  # five-minute steps, and the stop in usual swings: the usual five minutes of that place in the last 60 days, times the root of the length
MEMORY = 5  # years until what was seen counts half
FIRST, RECORD, SHARE = 60, 24, 0.4  # months before the first forecast, months until there is a record of them, how much of a forecast is believed until then
ORIGIN = pd.Timestamp("2000-01-01", tz="UTC").timestamp()


def marks(sec, price, last):
    """The first price at or after every five minutes since 2000, empty when there is none within them."""
    out, k = np.full(int((pd.Timestamp(last).tz_localize("UTC").timestamp() - ORIGIN) // 300) + 289, np.nan), ((sec - ORIGIN) // 300).astype(int)
    first = np.unique(k, return_index=True)[1]
    out[k[first]] = np.log(price[first]) * 1e4
    return out


def at(price, days, zone, clock, late=3):
    """Days x clocks: the price at these minutes of the clock, or the last one of the quarter of an hour before."""
    i = ((days.tz_localize(zone).as_unit("s").asi8[:, None] + np.atleast_1d(clock) * 60 - ORIGIN) // 300).astype(int)
    v = price[i]
    for back in range(1, late + 1):
        v = np.where(np.isfinite(v), v, price[np.maximum(i - back, 0)])
    return v


def causes(days, money, shares):
    """One row per weekday: only what is known at New York's close of the day before, and the calendar.
    `money`: every currency in dollars. `shares`: the logarithm of the S&P 500's close, the last one known on each weekday."""
    x, years = {"every day": np.ones(len(days))}, range(days[0].year, days[-1].year + 1)
    x |= {name: (days.dayofweek == n) - 0.2 for n, name in enumerate(("Monday", "Tuesday", "Wednesday", "Thursday", "Friday"))}
    dates = np.array(days.date)
    paid = np.isin(dates, list(settlement_days(years[0], years[-1])))
    open_, shut = open_days(years[0], years[-1]), {name: np.isin(dates, list(calendar)) for name, calendar in (
        ("New York", holidays.financial_holidays("NYSE", years=years)), ("London", holidays.country_holidays("GB", subdiv="ENG", years=years)), ("Tokyo", holidays.country_holidays("JP", years=years)))}
    end = open_.searchsorted(month_ends(open_))
    near = {off: days.isin(open_[[k for k in end + off if 0 <= k < len(open_)]]) * 1.0 for off in range(-3, 4)}
    x |= {"payment day in Tokyo": paid, "payment day, last week": paid & (days.day >= 25)} | {f"month end {off:+d}": flag for off, flag in near.items()}
    x |= {"month end +0 of a quarter": near[0] * (days.month % 3 == 0), "third Friday": (days.dayofweek == 4) & (days.day > 14) & (days.day < 22)}
    x["middle of the month"] = days.isin(pd.Series(open_, open_).groupby([open_.year, open_.month]).agg(lambda d: d.iloc[np.argmin(np.abs(d.dt.day - 15))]))
    x |= {"New York is closed": shut["New York"], "London alone is closed": shut["London"] & ~shut["New York"], "Tokyo is closed": shut["Tokyo"]}
    x["the day before New York is closed"] = np.r_[shut["New York"][1:], False] & ~shut["New York"]
    usual = lambda move: (move / move.abs().rolling(250, min_periods=60).mean().shift(1)).clip(-4, 4).shift(1).fillna(0.0).to_numpy()
    change = -pd.DataFrame({c: at(p, days, "America/New_York", 16 * 60 + 40)[:, 0] for c, p in money.items()}, days).diff().mean(axis=1)
    dollar = change.fillna(0.0).where(change.notna().cummax()).cumsum()
    for name, price in (("stocks", shares), ("dollar", dollar)):
        x |= {f"{name} yesterday": usual(price.diff()), f"{name}, days 2 to 5": usual(price.shift(1).diff(4)), f"{name}, month": usual(price.diff(20))}
    x |= {"stocks, month, at month end -1": x["stocks, month"] * near[-1], "stocks, month, at month end +0": x["stocks, month"] * near[0], "stocks yesterday, at month end +0": x["stocks yesterday"] * near[0]}
    return pd.DataFrame(x, days, dtype=float)


def blur(rows):
    """Each row over the neighbouring half hour of the clock."""
    k = np.exp(-0.5 * (np.arange(-9, 10) / 3) ** 2)
    return np.stack([np.convolve(np.pad(r, 9, mode="edge"), k / k.sum(), "valid") for r in rows])


def effects(x, moves, weight):
    """Causes x marks x currencies: least squares, then every effect pulled to zero as far as the noise says. Whether there is a signal is judged from its
    neighbours on the clock, half from the currency itself and half from all of them together."""
    w = weight[:, None]
    inverse = np.linalg.inv((x * w).T @ x + 1e-3 * weight.mean() * np.eye(x.shape[1]))
    found = np.tensordot(inverse @ (x * w).T, moves, 1)
    noise = (w[:, :, None] * (moves - np.tensordot(x, found, 1)) ** 2).sum(0) / weight.sum()
    size = found**2 / (np.diag(inverse @ ((x * w * w).T @ x) @ inverse)[:, None, None] * noise)
    own = np.stack([np.maximum(blur(size[:, :, c]) - 1.5, 0) for c in range(moves.shape[2])], 2)
    signal = (np.maximum(blur(size.mean(2)) - 1, 0)[:, :, None] + own) / 2
    return found * signal / (signal + 1)


def months(first, last):
    """Every month of these years, as one number each."""
    return list(range(first * 12 + 1, last * 12 + 13))


def path_of(place, days, money):
    """Days x marks x currencies: the prices of one trading place."""
    zone, start, stop = PLACES[place]
    clock = np.arange(start, stop + 1, 5)
    return clock, np.stack([at(p, days, zone, clock) for p in money.values()], 2)


def forecasts(days, x, moves, order):
    """Every month from those that come before it in `order`, times the share of the earlier forecasts that came true around that minute; and what it learned for each month."""
    month, seen, told, learned = (days.year * 12 + days.month).to_numpy(), np.nan_to_num(moves), np.full(moves.shape, np.nan), {}
    order, (both, mine) = [m for m in order if m in set(month)], np.zeros((2, moves.shape[1]))
    for n, m in enumerate(order[FIRST:]):
        known, now = np.isin(month, order[: FIRST + n]), month == m
        age = np.abs((days[known] - days[now][0 if order[0] < m else -1]).days.to_numpy()) / 365.25
        limit, share = 6 * np.nanstd(moves[known], axis=0), np.full(moves.shape[1], SHARE)
        if n >= RECORD:
            pull, near = 0.5 * mine.mean(), blur(np.stack([both, mine]))
            share = np.clip((near[0] + pull * both.sum() / mine.sum()) / (near[1] + pull), 0, 1.2)
        effect = effects(x[known], np.clip(seen[known], -limit, limit), 0.5 ** (age / MEMORY))
        guess = np.tensordot(x[now], effect, 1)
        both += (guess * seen[now]).sum((0, 2))
        mine += (np.where(np.isfinite(moves[now]), guess, 0) ** 2).sum((0, 2))
        learned[m] = effect * share[None, :, None]
        told[now] = np.tensordot(x[now], learned[m], 1)
    return told, learned


def choose(place, days, clock, path, x, guess, learned, pairs):
    """One stretch per day and pair, the one that promises most after costs for the risk of its length (its root), when it promises anything.
    The stop is looked at every five minutes and filled at the price of that minute; `fill` of flow_map.py looks at every quote."""
    moves, rows, month = np.diff(path, axis=1), [], (days.year * 12 + days.month).to_numpy()
    leg = lambda v, c: v[:, :, list(LEGS).index(c)] if c != "USD" else np.zeros(v.shape[:2])
    for pair in pairs:
        told, came = (leg(v, pair[:3]) - leg(v, pair[3:]) for v in (guess, moves))
        told = np.concatenate([np.zeros((len(days), 1)), np.cumsum(told, 1)], 1)
        swing = np.sqrt(pd.DataFrame(came**2).mean(axis=1).rolling(60, min_periods=40).mean().shift(1).to_numpy())  # the usual size of five minutes lately
        worth = np.stack([np.pad((np.abs(told[:, h:] - told[:, :-h]) - COST[pair]) / np.sqrt(h), ((0, 0), (0, h)), constant_values=-np.inf) for h in range(SHORTEST, LONGEST + 1)], 2)
        flat = np.where(np.isfinite(worth), worth, -np.inf).reshape(len(days), -1)
        best = flat.argmax(1)
        day = np.flatnonzero((flat[np.arange(len(days)), best] > 0) & np.isfinite(swing))
        i, h = best[day] // worth.shape[2], best[day] % worth.shape[2] + SHORTEST
        side = np.sign(told[day, i + h] - told[day, i])
        price, swing = leg(path, pair[:3]) - leg(path, pair[3:]), swing[day] * np.sqrt(h)
        way = side[:, None] * (price[day[:, None], np.minimum(i[:, None] + np.arange(LONGEST + 1), (i + h)[:, None])] - price[day, i][:, None])
        out = np.where((way <= -STOP * swing[:, None]).any(1), (way <= -STOP * swing[:, None]).argmax(1), LONGEST)
        why = np.empty(len(day), object)
        for m, effect in learned.items():
            part = np.concatenate([np.zeros((len(effect), 1)), np.cumsum((leg(effect, pair[:3]) - leg(effect, pair[3:])), 1)], 1)
            g = np.flatnonzero(month[day] == m)
            why[g] = x.columns[(side[g] * x.to_numpy()[day[g]].T * (part[:, (i + h)[g]] - part[:, i[g]])).argmax(0)]
        rows.append(pd.DataFrame({"place": place, "pair": pair, "day": days[day], "start": clock[i], "end": clock[i + h], "side": side, "why": why, "hope": np.abs(told[day, i + h] - told[day, i]) - COST[pair],
                                  "swing": swing, "net": way[np.arange(len(day)), out] - COST[pair]}))
    return pd.concat(rows)


def one_account(t):
    """At each place and day what promises most for its risk first, and no currency bought or sold twice."""
    t, keep = t.assign(rank=-t["hope"] / t["swing"]).sort_values(["day", "place", "rank"], kind="stable").drop(columns="rank"), []
    for _, g in t.groupby(["day", "place"], sort=False):
        used = set()
        for pair, side in zip(g["pair"], g["side"]):
            both = {(pair[:3], side), (pair[3:], -side)}
            keep.append(not both & used)
            used |= both if keep[-1] else set()
    return t[keep].reset_index(drop=True)
