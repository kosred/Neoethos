"""Audit the four-leg FX quote experiment on #62. No file or network I/O.

Use only independently isolated, sorted pre-2025 quotes. In fix_quotes.py
(97d1bd4a), call fills instead of the original inside collect. Rebuild the
table from permitted ticks, as the original summary has no hit timestamps.
Run coverage(table) after the pivot in report. For paired historical contrasts
replace the original `whole` with coverage(table)['paired'] on every arm
and report exclusions. Never sum over missing legs with skipna=True. This is descriptive:
complete days are known only after the fact. Never infer executable returns
on incomplete days or silently assume liquidation. No queue or depth model.
"""
import numpy as np

LEGS = ((1, "a", "b"), (-1, "b", "c"), (1, "c", "d"), (-1, "e", "f"))
USD_SIDE = {"eur_usd": -1, "gbp_usd": -1, "aud_usd": -1, "nzd_usd": -1, "usd_jpy": 1}


def fills(sec, bid, ask, when, wait=300, late=60):
    """Aligned arrays, seconds in increasing order (ties in feed order).

    Preserve the original +1s observation lag and 60s freshness convention.
    An exact deadline touch qualifies. Later quotes can only fill fallback.
    """
    deadline = when + wait
    post, market, fallback = np.searchsorted(sec, [when - wait + 1, when + 1, deadline])
    end = np.searchsorted(sec, deadline, side="right")

    def fresh(i, at):
        return i < len(sec) and 0 <= sec[i] - at <= late

    out = dict.fromkeys(("mid", "buy_market", "sell_market", "buy_passive",
                         "sell_passive", "buy_waited", "sell_waited"), np.nan)
    if fresh(market, when + 1):
        out.update(mid=(bid[market] + ask[market]) / 2,
                   buy_market=ask[market], sell_market=bid[market])
    if not fresh(post, when - wait + 1):
        return out
    for side, same, other, crosses in (("buy", bid, ask, np.less_equal),
                                        ("sell", ask, bid, np.greater_equal)):
        limit = same[post]
        if crosses(other[post:end], limit).any():
            out[side + "_passive"] = limit
            out[side + "_waited"] = 1.0
        elif fresh(fallback, deadline):
            out[side + "_passive"] = other[fallback]
            out[side + "_waited"] = 0.0
    return out


def coverage(table):
    """Count the eight desired order sides per pair-day, including reversals.

    table is the pair/day by field/moment pivot, with all scheduled rows.
    The return masks follow table.index. CSV flags must be numeric 0/1/NaN.
    """
    sign = np.array([USD_SIDE[p] for p in table.index.get_level_values("pair")])
    counts = {}
    for arm in ("market", "passive", "waited"):
        columns = []
        for direction, start, end in LEGS:
            for moment, action in ((start, direction), (end, -direction)):
                def values(side):
                    return table[side + "_" + arm][moment].to_numpy(dtype=float)
                columns.append(np.where(action * sign > 0, values("buy"), values("sell")))
        counts[arm] = np.stack(columns, axis=1)
    market = np.isfinite(counts["market"]).all(axis=1)
    passive = np.isfinite(counts["passive"]).all(axis=1)
    paired = market & passive
    flags = counts["waited"][paired]
    if not np.isin(flags, (0, 1)).all():
        raise ValueError("unresolved order on a paired day")
    return dict(market=market, passive=passive, paired=paired,
                hits=int(flags.sum()), orders=flags.size)


def randomized_check():
    """Compare both sides against a sequential scan, including tied ticks."""
    rng = np.random.default_rng(62)
    points = [-310, -299, -298, -240, -239, -238, -1, 1, 61, 62, 90,
              299.999, 300, 300.001, 331, 360, 361]
    for _ in range(5000):
        sec = np.sort(rng.choice(points, size=rng.integers(0, 20)))
        bid = rng.integers(93, 105, len(sec))
        ask = bid + rng.integers(1, 3, len(sec))
        got = fills(sec, bid, ask, 0)
        for side in ("buy", "sell"):
            limit = None
            market = passive = hit = np.nan
            for t, b, a in zip(sec, bid, ask):
                own, opposite = (b, a) if side == "buy" else (a, b)
                if 1 <= t <= 61 and np.isnan(market):
                    market = opposite
                if -299 <= t <= -239 and limit is None:
                    limit = own
                if limit is None:
                    continue
                if t <= 300 and (opposite <= limit if side == "buy" else opposite >= limit):
                    hit = 1
                    passive = limit
            if limit is not None and np.isnan(hit):
                for t, b, a in zip(sec, bid, ask):
                    if 300 <= t <= 360:
                        hit = 0
                        passive = a if side == "buy" else b
                        break
            result = [got[side + "_" + col] for col in ("market", "passive", "waited")]
            assert np.array_equal([market, passive, hit], result, equal_nan=True)
    print("5000 synthetic paths matched a sequential scan")


def check():
    import pandas as pd

    def buy(t):
        return fills(np.array([-299, 1, t]), np.array([100, 100, 98]),
                     np.array([101, 101, 99]), 0)

    assert buy(300)["buy_waited"] == 1 and buy(300)["buy_passive"] == 100
    for t in (300.001, 331, 360):
        assert buy(t)["buy_waited"] == 0 and buy(t)["buy_passive"] == 99
    assert np.isnan(buy(361)["buy_passive"]) and buy(361)["buy_market"] == 101
    t = np.array([-299, 1, 300.001])
    sold = fills(t, np.array([100, 100, 102]), np.array([101, 101, 103]), 0)
    assert sold["sell_waited"] == 0 and sold["sell_passive"] == 102
    early = fills(t[:2], np.array([100, 98]), np.array([101, 99]), 0)
    assert early["buy_waited"] == 1 and np.isnan(early["sell_waited"])
    assert early["sell_market"] == 98
    two = fills(np.array([-299, 1, 300, 300]), np.array([100, 100, 100, 98]),
                np.array([101, 101, 101, 99]), 0)
    assert two["buy_waited"] == 1
    rows = []
    for pair in ("eur_usd", "usd_jpy"):
        for moment in "abcdef":
            q = buy(331)
            q["buy_waited"] = float(moment == "b")
            if pair == "usd_jpy" and moment == "a":
                q["buy_passive"] = q["buy_waited"] = np.nan
            rows.append(dict(pair=pair, day=1, moment=moment, **q))
    table = pd.DataFrame(rows).pivot(index=["pair", "day"], columns="moment")
    stats = coverage(table)
    assert stats["market"].tolist() == [True, True]
    assert stats["paired"].tolist() == [True, False]
    assert stats["hits"] == 2 and stats["orders"] == 8
    for fee in (0.7, 0.4):
        # Arithmetic annualization only. Break-even quote cost uses a daily
        # equal-weight panel and the rounded reported gross of 2.47 bp/day.
        print(f"fee {fee:.1f} bp, gross less fees {(2.47 - 4*fee)*2.52:+.3f}%/yr,"
              f" break-even execution cost {2.47/4-fee:+.4f} bp/leg")


if __name__ == "__main__":
    check()
    randomized_check()
